"""Input fidelity, worker cache, audio validity and bounded memory regressions."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from local_tts_renderer import cli_audio_utils as audio, cli_entry, scheduler_args, scheduler_jobs
from local_tts_renderer.cli_cache import load_chapters_from_cache
from local_tts_renderer.cli_runtime import parse_args
from local_tts_renderer.scheduler_completion import CompletionCache, is_job_complete
from local_tts_renderer.scheduler_types import WorkerConfig
from local_tts_renderer.sources import markdown
from local_tts_renderer.sources.model import SourceChapter as Chapter, SourceDocument, SourceMetadata, SourceNavigationNode
from local_tts_renderer.worker_snapshot import SnapshotReader
from test_segment_render import runtime, execute  # noqa: F401


def test_markdown_structure_and_cleaning(tmp_path):
    source = tmp_path / 'test.md'
    source.write_text('\ufeff---\n# Fake\ntitle: Cache\n---\n# First\n1945. End of war.\n'
                      '~~~~\n# Hidden\n~~~\n# Still hidden\n~~~~\n'
                      '```python\n# Hidden too\n```\n# Second\n2 < 3 and 5 > 4.\n<b>Bold</b>',
                      encoding='utf-8')
    chapters = markdown.load(source).chapters
    assert [c.title for c in chapters] == ['First', 'Second']
    assert chapters[0].text == '1945. End of war.'
    assert '2 < 3 and 5 > 4.' in chapters[1].text
    assert 'Bold' in chapters[1].text and '<b>' not in chapters[1].text
    assert markdown.strip_front_matter('---\ntitle: hidden\n---') == ''
    assert markdown.clean_markdown('1. Item') == 'Item'
    assert markdown._split_text_by_limit('word\nsecond\nthird', 7) == ['word', 'second', 'third']
    assert markdown._split_text_by_limit('word\n\nsecond', 4) == ['word', 'seco', 'nd']


def test_literal_brackets_and_file_globs(tmp_path):
    paths = [tmp_path / name for name in ['[a].md', 'a.md', 'notes.json']]
    for path in paths:
        path.touch()
    (tmp_path / 'nested.md').mkdir()
    assert cli_entry.expand_inputs([str(paths[0])]) == [paths[0]]
    assert scheduler_args.expand_inputs([str(paths[0])]) == [paths[0]]
    assert scheduler_args.expand_inputs([str(tmp_path / '*')]) == paths[:2]
    assert scheduler_args.expand_inputs([str(paths[-1])]) == paths[-1:]


def test_cli_no_readable_chapters_and_invalid_output_before_model(tmp_path, monkeypatch):
    source = tmp_path / 'empty.md'
    source.write_text('---\nkey: value\n---\n')
    monkeypatch.setattr(cli_entry, 'initialize_session', lambda *_: pytest.fail('unexpected initialization'))
    for flags in ([], ['--list-chapters'], ['--output-name', '../escape'], ['--output-subdir', '/outside']):
        monkeypatch.setattr(sys, 'argv', ['render', '--input', str(source), '--out', str(tmp_path), *flags])
        assert cli_entry.main(parse_args()) == 2


def test_indexed_navigation_and_preview_match_reading_order(tmp_path, monkeypatch, capsys):
    source = tmp_path / 'Book.epub'
    source.touch()
    document = SourceDocument(source, SourceMetadata('Book'),
        [Chapter('Start', 'A'), Chapter('Inside', 'B', 'Group'), Chapter('End', 'C')],
        [SourceNavigationNode('Group', children=[SourceNavigationNode('Nested')])])
    monkeypatch.setattr(cli_entry, 'load_source', lambda *_: document)
    monkeypatch.setattr(sys, 'argv', ['render', '--input', str(source), '--out', str(tmp_path), '--list-chapters'])
    assert cli_entry.main(parse_args()) == 0
    output = capsys.readouterr().out
    assert 'Nested' in output and '  2. Inside' in output and f'{tmp_path.as_posix()}/book/' in output
    assert output.index('01-Start') < output.index('02-Group/01-Inside') < output.index('03-End')


@pytest.mark.parametrize('invalid', [None, {'title': 'b'}, {'title': 'b', 'text': 42},
                                   {'title': 'b', 'text': 'B', 'group': 2}, {'title': 'b', 'text': '  '}])
def test_bad_cache_rejected_without_dropping_or_renumbering(tmp_path, invalid):
    path = tmp_path / 'index.json'
    path.write_text(json.dumps([{'title': 'a', 'text': 'A'}, invalid, {'title': 'c', 'text': 'C'}]))
    with pytest.raises(ValueError, match='index 2'):
        load_chapters_from_cache(path)


def test_chapter_snapshot_is_bound_atomic_and_replaces_parser(tmp_path, monkeypatch, runtime):
    from local_tts_renderer import atomic_io
    source = tmp_path / 'book.md'
    source.write_text('# One\nFirst.\n# Two\nSecond.')
    other = tmp_path / 'other.md'
    other.write_bytes(source.read_bytes())
    out = tmp_path / 'out'
    publish = atomic_io.os.replace
    published = []

    def observe(temp, target):
        if Path(target).parent.name == 'documents':
            assert len(json.loads(Path(temp).read_text())['document']['chapters']) == 2
            published.append(Path(target))
        return publish(temp, target)

    monkeypatch.setattr(atomic_io.os, 'replace', observe)
    jobs, _, caches = scheduler_jobs.build_jobs([source], out, False, job_max_chars=0)
    path = caches[source]
    assert published == [path]
    monkeypatch.setattr(cli_entry, 'load_source', lambda *_: pytest.fail('source reparsed'))
    monkeypatch.setattr(sys, 'argv', ['batch', '--input', str(source), '--out', str(out), '--warmup-text', ''])
    args = scheduler_args.parse_args()
    assert execute(jobs[1], source, args, path, monkeypatch) == 0
    assert runtime == ['Second.']
    assert execute(jobs[0], other, args, path, monkeypatch) == 2
    args.md_single_chapter = True
    assert execute(jobs[0], source, args, path, monkeypatch) == 2
    args.md_single_chapter = False
    source.write_text('# One\nChanged.')
    assert execute(jobs[0], source, args, path, monkeypatch) == 2
    path.write_text('{}')
    with pytest.raises(ValueError):
        SnapshotReader().load(path, source)


def test_scheduler_caps_and_completion_index(tmp_path, monkeypatch, runtime):
    source = tmp_path / 'book.md'
    source.write_text('# One\nFirst.')
    out = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', ['batch', '--input', str(source), '--out', str(out), '--max-chars', '40',
                                      '--max-phoneme-chars', '0', '--warmup-text', ''])
    args = scheduler_args.parse_args()

    def plan(**settings):
        return scheduler_jobs.build_jobs([source], out, False, max_chars=40, job_max_chars=0,
                                         render_settings=dict(max_phoneme_chars=0, **settings))

    jobs, _, caches = plan()
    for provider in ('CPUExecutionProvider', 'CUDAExecutionProvider'):
        assert scheduler_jobs.choose_worker_max_chars(WorkerConfig('w', provider), jobs[0], args) == 40
    assert execute(jobs[0], source, args, caches[source], monkeypatch) == 0
    assert plan()[1] and plan(voice='other')[0] and plan(mp3_only=False)[0]
    chapter = Chapter('One', 'First.')
    index = CompletionCache([chapter], {})

    class ForbidScan:
        def __iter__(self):
            pytest.fail('entire book iterated for one job')

    assert is_job_complete(out, jobs[0], chapter, ForbidScan(), index)


@pytest.mark.parametrize('values', [[], [np.nan], [np.inf], [-np.inf], [0, np.nan, 0]])
def test_invalid_audio_is_rejected_before_trimming(values):
    engine = SimpleNamespace(create=lambda *_a, **_k: (values, 24000))
    with pytest.raises(ValueError):
        audio.create_audio_with_retry(engine, 'A long sentence for the synthesizer.', 'v', 1, 'en', 'light')


def test_unrelated_onnx_errors_do_not_retry():
    calls = []

    def fail(text, **kw):
        calls.append(text)
        raise RuntimeError('ONNXRuntimeError: unavailable provider')

    with pytest.raises(RuntimeError, match='unavailable provider'):
        audio.create_audio_with_retry(SimpleNamespace(create=fail), 'Test sentence. ' * 10, 'v', 1, 'en', 'off')
    assert len(calls) == 1


def test_mp3_streaming_and_atomic_failure(tmp_path, monkeypatch):
    wav = tmp_path / 'input.wav'
    mp3 = tmp_path / 'output.mp3'
    sf.write(wav, np.zeros((200000, 2)), 24000)
    monkeypatch.setattr(sf, 'read', lambda *_a, **_k: pytest.fail('whole WAV read'))
    audio.write_mp3_from_wav(wav, mp3, 128, False)
    assert sf.info(mp3).channels == 2
    original = mp3.read_bytes()
    with pytest.raises(FileExistsError):
        audio.write_mp3_from_wav(wav, mp3, 128, False)
    blocks = []

    def encode(data):
        blocks.append(len(data))
        if len(blocks) == 2:
            raise OSError('disk failure')
        return b'partial'

    monkeypatch.setattr(audio, 'build_mp3_encoder', lambda **kw: SimpleNamespace(encode=encode))
    with pytest.raises(OSError, match='disk failure'):
        audio.write_mp3_from_wav(wav, mp3, 128, True)
    assert blocks == [65536 * 4] * 2
    assert mp3.read_bytes() == original and set(tmp_path.iterdir()) == {mp3, wav}


def test_track_numbers_are_unique_and_ordered():
    prefixes = ['03', '04-01', '04-02-01', '04-02-02', '04-03', '05']
    numbers = [audio.extract_track_number(prefix + ' - Title', 1) for prefix in prefixes]
    assert min(numbers) > 0 and numbers == sorted(set(numbers))
