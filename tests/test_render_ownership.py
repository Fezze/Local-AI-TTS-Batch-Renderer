"""Cross-job isolation, committed audio and resumable group boundaries."""
import os
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from mutagen.easyid3 import EasyID3

from local_tts_renderer import cli_render_cleanup as cleanup, cli_render_flow as flow
from local_tts_renderer.cli_models import AudioMetadata, PartialRunComplete
from local_tts_renderer.cli_resume import ResumeCheckpointError
from local_tts_renderer.render_guard import output_lease, validate_output_names
from local_tts_renderer.sources import SourceChapter as Chapter


@pytest.fixture
def render(tmp_path, monkeypatch):
    monkeypatch.setattr(flow, 'CREATE_AUDIO_WITH_RETRY',
                        lambda **kw: ([np.zeros(6000, dtype=np.float32)], 24000))
    options = dict(kokoro=None, chapters=[Chapter('One', 'First sentence.')],
                   base_output_dir=tmp_path, output_root=tmp_path / 'book', group_dir_map={},
                   voice='v', lang='en-us', trim_mode='off', speed=1.0, max_chars=80, silence_ms=0,
                   max_part_minutes=5, keep_chunks=False, mp3_only=False, force=False, heartbeat_seconds=0)
    return lambda **changes: flow.render_audio(**{**options, **changes})


def complete(root, chapters, **settings):
    return cleanup.load_complete_manifest(
        manifest_path=root / 'book.json', base_output_dir=root, output_root=root / 'book',
        final_stem_override=None, expected_chapters=[(c.title, c.text) for c in chapters],
        expected_settings=settings)


def test_document_cleanup_and_resume_preserve_unrelated_files(tmp_path, render):
    chapters = [Chapter('One', 'One.'), Chapter('Two', 'Two.')]
    files = [tmp_path / 'mp3/book/foreign.mp3', tmp_path / 'wav/book/misc/notes.txt',
             tmp_path / 'wav/book/other.wav', tmp_path / 'book-chunks/readme']
    for file in files:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b'unrelated')
    with pytest.raises(PartialRunComplete):
        render(chapters=chapters, max_part_minutes=.001, max_parts_per_run=1)
    manifest = render(chapters=chapters, max_part_minutes=.001)
    assert len(manifest['parts']) == 2
    render(chapters=chapters, force=True)
    assert not Path(manifest['parts'][1]['mp3_path']).exists()
    assert all(p.read_bytes() == b'unrelated' for p in files)


def test_aborted_document_removes_only_pending_files(tmp_path, render, monkeypatch):
    unrelated = tmp_path / 'mp3/book/special.mp3'
    with monkeypatch.context() as scoped:
        scoped.setattr(flow.OutputPartWriter, 'close', lambda self: (_ for _ in ()).throw(OSError('fail')))
        with pytest.raises(OSError):
            render()
    unrelated.write_bytes(b'keep')
    assert (tmp_path / 'book.pending.json').is_file()
    assert render()['parts']
    assert not (tmp_path / 'book.pending.json').exists()
    assert unrelated.read_bytes() == b'keep'


@pytest.mark.parametrize('invalid', [dict(max_chars=0), dict(max_phoneme_chars=-1),
    dict(max_part_minutes=float('inf')), dict(speed=float('nan')), dict(silence_ms=-1),
    dict(chapters=[]), dict(max_parts_per_run=-1)])
def test_bad_plan_does_not_delete_finished_audio(render, tmp_path, invalid):
    part = render()['parts'][0]
    paths = [Path(part['mp3_path']), Path(part['wav_path']), tmp_path / 'book.json']
    original = [p.read_bytes() for p in paths]
    with pytest.raises(ValueError):
        render(**invalid, force=True, fresh=True)
    assert [p.read_bytes() for p in paths] == original


@pytest.mark.parametrize(('directory', 'name'), [('a/../b', 'x'), ('/tmp', 'x'), (r'C:\docs', 'x'),
        ('ok', r'..\escape'), ('ok', '/escaped'), ('ok', 'D:bad'), ('ok', 'a/b'), ('ok', '..')])
def test_reject_unsafe_output_names(directory, name):
    with pytest.raises(ValueError):
        validate_output_names(directory, name)


def test_symlinked_group_cannot_receive_audio(tmp_path, render):
    foreign = tmp_path / 'unrelated'
    foreign.mkdir()
    folder = tmp_path / 'mp3/book'
    folder.mkdir(parents=True)
    try:
        (folder / 'A').symlink_to(foreign, target_is_directory=True)
    except OSError:
        pytest.skip('Symlinks unavailable')
    with pytest.raises(ValueError):
        render(chapters=[Chapter('One', 'Text.', 'A')], group_dir_map={'A': Path('A')}, force=True)
    assert not list(foreign.iterdir())


def test_lease_is_exclusive_across_processes_but_supports_siblings(tmp_path, render):
    code = """
from pathlib import Path
import sys
from local_tts_renderer.render_guard import output_lease
root = Path(sys.argv[1])
try:
    with output_lease(root, root / 'book', 'One'):
        sys.exit(1)
except BlockingIOError:
    pass
with output_lease(root, root / 'book', 'Two'):
    pass
"""
    with output_lease(tmp_path, tmp_path / 'book', 'One'):
        subprocess.run([sys.executable, '-c', code, str(tmp_path)], check=True, timeout=20,
                       env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})
        with pytest.raises(BlockingIOError):
            render(force=True)
    assert render()['parts']


def test_adjacent_duplicate_titles_and_group_return_resume(tmp_path, render, monkeypatch):
    chapters = [Chapter('Title', label, group) for label, group in
                [('First.', 'A'), ('Second.', 'B'), ('Third.', 'A')]]
    settings = dict(chapters=chapters, group_dir_map={'A': Path('A'), 'B': Path('B')},
                    max_parts_per_run=1)
    for count in (1, 2):
        with pytest.raises(PartialRunComplete):
            render(**settings)
        state = json.loads((tmp_path / 'book.resume.json').read_text())
        assert len(state['output_parts']) == count
    manifest = render(**settings)
    assert [p['part'] for p in manifest['parts']] == [1, 1, 2]
    assert len({p['mp3_path'] for p in manifest['parts']}) == 3
    monkeypatch.setattr(cleanup, 'list_render_artifacts', lambda **kw: pytest.fail('directory scan'))
    assert complete(tmp_path, chapters)
    assert not complete(tmp_path, [Chapter('Title', 'First. Second.'), Chapter('Title', 'Third'), Chapter('Title', '.')])
    manifest['chunks'][1]['chapter_index'] = 1
    (tmp_path / 'book.json').write_text(json.dumps(manifest))
    assert not complete(tmp_path, chapters)


def test_relative_part_paths_and_truncation_on_resume(tmp_path, render):
    args = dict(chapters=[Chapter('One', 'First.'), Chapter('Two', 'Second.')], max_part_minutes=.001)
    with pytest.raises(PartialRunComplete):
        render(**args, max_parts_per_run=1)
    path = tmp_path / 'book.resume.json'
    state = json.loads(path.read_text())
    part = state['output_parts'][0]
    mp3 = Path(part['mp3_path'])
    original = mp3.read_bytes()
    for key in ('mp3_path', 'wav_path'):
        part[key] = str(Path(part[key]).relative_to(tmp_path))
    path.write_text(json.dumps(state))
    mp3.write_bytes(original[:100])
    with pytest.raises(ResumeCheckpointError):
        render(**args)
    mp3.write_bytes(original)
    original_path = part['mp3_path']
    part['mp3_path'] = part['wav_path']
    path.write_text(json.dumps(state))
    with pytest.raises(ResumeCheckpointError):
        render(**args)
    part['mp3_path'] = original_path
    path.write_text(json.dumps(state))
    assert len(render(**args)['parts']) == 2
    assert mp3.read_bytes() == original


def test_completion_requires_configuration_and_each_stream(tmp_path, render):
    chapters = [Chapter('One', 'First sentence.')]
    manifest = render()
    part = manifest['parts'][0]
    assert complete(tmp_path, chapters, mp3_only=False, speed=1)
    for key, other in dict(voice='x', speed=2, lang='fr', trim_mode='light', silence_ms=150,
                           max_part_minutes=10, keep_chunks=True, mp3_only=True).items():
        assert not complete(tmp_path, chapters, **{key: other})
    audio = Path(part['mp3_path'])
    content = audio.read_bytes()
    audio.write_bytes(content[:len(content) // 2])
    assert not complete(tmp_path, chapters)
    audio.write_bytes(content)
    part['mp3_path'], part['wav_path'] = part['wav_path'], part['mp3_path']
    (tmp_path / 'book.json').write_text(json.dumps(manifest))
    assert not complete(tmp_path, chapters)
    part['mp3_path'], part['wav_path'] = part['wav_path'], None
    (tmp_path / 'book.json').write_text(json.dumps(manifest))
    assert not complete(tmp_path, chapters, mp3_only=False)


def test_keep_chunks_and_group_album_without_duplicate_directory(tmp_path, render):
    chapter = Chapter('One', 'First.', 'Book / My Album')
    result = render(chapters=[chapter], keep_chunks=True, mp3_only=True, audio_metadata=AudioMetadata('Book'),
                    output_root=tmp_path / 'book/album', final_stem_override='01-One')
    part = result['parts'][0]
    assert part['wav_path'] is None
    assert (tmp_path / 'book/album/01-One-chunks/0001.wav').is_file()
    assert Path(part['mp3_path']).parent == tmp_path / 'mp3/book/album'
    assert EasyID3(part['mp3_path'])['album'] == ['My Album']


def test_chapter_and_its_physical_part_share_lease(tmp_path):
    root = tmp_path / 'book'
    with output_lease(tmp_path, root, '04-01 - Title'):
        with output_lease(tmp_path, root, '04-02 - Title'):
            with pytest.raises(BlockingIOError), output_lease(tmp_path, root, '04-Title'):
                pytest.fail('whole chapter could remove an active part')


def test_nested_checkpoint_resolves_relative_artifacts_from_output_base(tmp_path, render):
    root = tmp_path / 'book/01-Volume'
    args = dict(output_root=root, final_stem_override='02-Section',
                chapters=[Chapter('Section', 'First sentence. Second sentence.')],
                max_chars=17, max_part_minutes=.001)
    with pytest.raises(PartialRunComplete):
        render(**args, max_parts_per_run=1)
    checkpoint = root / '02-Section.resume.json'
    state = json.loads(checkpoint.read_text())
    part = state['output_parts'][0]
    paths = [Path(part[k]) for k in ('mp3_path', 'wav_path')]
    for key, path in zip(('mp3_path', 'wav_path'), paths):
        part[key] = str(path.relative_to(tmp_path))
    expected = [p.read_bytes() for p in paths]
    checkpoint.write_text(json.dumps(state))
    manifest = render(**args)
    assert [p.read_bytes() for p in paths] == expected
    assert len(manifest['parts']) == 2 and not checkpoint.exists()


def test_legacy_manifest_rejects_non_audio_and_wrong_roots(tmp_path, render):
    chapters = [Chapter('One', 'First sentence.')]
    manifest = render()
    part = manifest['parts'][0]
    for kind in ('mp3', 'wav'):
        part.pop(kind + '_sha256')
    path = tmp_path / 'book.json'
    path.write_text(json.dumps(manifest))
    assert complete(tmp_path, chapters)
    audio = Path(part['mp3_path'])
    wrong = tmp_path / 'wav/book/book.mp3'
    wrong.write_bytes(audio.read_bytes())
    part['mp3_path'] = str(wrong)
    path.write_text(json.dumps(manifest))
    assert not complete(tmp_path, chapters)
    part['mp3_path'] = str(audio)
    path.write_text(json.dumps(manifest))
    audio.write_bytes(b'not audio')
    assert not complete(tmp_path, chapters)
