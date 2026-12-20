from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from local_tts_renderer import cli_entry, cli_render_flow, scheduler_args
from local_tts_renderer.cli_resume import ResumeCheckpointError
from local_tts_renderer.scheduler_jobs import build_jobs, build_worker_command
from test_epub_logical_chapters import make_epub


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    model = tmp_path/'model.onnx'; model.write_bytes(b'test model')
    voices = tmp_path/'voices.bin'; voices.write_bytes(b'test voices')
    monkeypatch.setattr(cli_entry, 'ensure_model_files', lambda _: (model,voices))
    monkeypatch.setattr(cli_entry, 'configure_runtime_temp_dir', lambda **kw: tmp_path)
    monkeypatch.setattr(cli_entry, 'enable_windows_espeak_fallback', lambda: None)
    monkeypatch.setattr(cli_entry, 'configure_onnx_provider', lambda **kw: 'CPUExecutionProvider')
    session = SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(cli_entry, 'get_kokoro_class', lambda: lambda *args: SimpleNamespace(sess=session))
    monkeypatch.setattr(cli_entry, 'get_onnxruntime', lambda: SimpleNamespace(get_available_providers=lambda: ['CPUExecutionProvider']))
    synthesized = []
    def fake_audio(**kw):
        synthesized.append(kw['text'])
        return [np.zeros(2400,dtype=np.float32)],24000
    monkeypatch.setattr(cli_render_flow,'CREATE_AUDIO_WITH_RETRY',fake_audio)
    return synthesized


def source_and_args(tmp_path, monkeypatch):
    source=tmp_path/'book.epub'
    doc=make_epub(source,{'all.xhtml':'<h1>Chapter</h1>'+''.join(f'<p>Paragraph {i} begins. Another complete sentence follows.</p>' for i in range(15))})
    monkeypatch.setattr(sys,'argv',['batch','--input',str(source),'--out',str(tmp_path/'out'),
                                  '--job-max-chars','190','--warmup-text','','--heartbeat-seconds','0',
                                  '--max-chars','40','--max-phoneme-chars','40','--max-part-minutes','10'])
    args=scheduler_args.parse_args()
    return source,doc,args


def execute(job, source, args, cache, monkeypatch):
    command=build_worker_command(Path(sys.executable),Path('unused'),args,source,job,40,cache)
    monkeypatch.setattr(sys,'argv',['render',*command[4:]])
    return cli_entry.main()


def test_segment_render_out_of_order_then_skip_complete(tmp_path, monkeypatch, runtime):
    source,doc,args=source_and_args(tmp_path,monkeypatch)
    jobs,_,cache=build_jobs([source],Path(args.output_dir),False,job_max_chars=190,max_chars=40,max_phoneme_chars=40,max_part_minutes=args.max_part_minutes)
    assert len(jobs)>2 and len(doc.chapters)==1
    for job in reversed(jobs):
        assert execute(job,source,args,cache[source],monkeypatch)==0
    texts=[]
    artifact_paths=[]
    for job in jobs:
        manifest=json.loads((Path(args.output_dir)/job.output_subdir/(job.output_name+'.json')).read_text())
        assert {chunk['chapter'] for chunk in manifest['chunks']}=={'Chapter'}
        texts.extend(chunk['text'] for chunk in manifest['chunks'])
        artifact_paths.extend(part['mp3_path'] for part in manifest['parts'])
    assert ' '.join(' '.join(texts).split())==' '.join(doc.chapters[0].text.split())
    assert len(set(artifact_paths))==len(artifact_paths)
    assert all(Path(path).stat().st_size>0 for path in artifact_paths)
    again,skipped,_=build_jobs([source],Path(args.output_dir),False,job_max_chars=190,max_chars=40,max_phoneme_chars=40,max_part_minutes=args.max_part_minutes)
    assert again==[] and len(skipped)==len(jobs)


def test_segment_interrupt_keeps_other_outputs_and_resumes_exactly(tmp_path, monkeypatch, runtime):
    source,doc,args=source_and_args(tmp_path,monkeypatch)
    output=Path(args.output_dir)
    jobs,_,cache=build_jobs([source],output,False,job_max_chars=190,max_chars=40,max_phoneme_chars=40,max_part_minutes=args.max_part_minutes)
    assert execute(jobs[1],source,args,cache[source],monkeypatch)==0
    sibling=output/jobs[1].output_subdir/(jobs[1].output_name+'.json')
    sibling_bytes=sibling.read_bytes()
    original_write=cli_render_flow.OutputPartWriter.write_audio
    def interrupt_after_chunk(self,audio):
        original_write(self,audio)
        cli_render_flow.request_termination()
    monkeypatch.setattr(cli_render_flow.OutputPartWriter,'write_audio',interrupt_after_chunk)
    before=len(runtime)
    with pytest.raises(KeyboardInterrupt):
        execute(jobs[0],source,args,cache[source],monkeypatch)
    checkpoint=output/jobs[0].output_subdir/(jobs[0].output_name+'.resume.json')
    assert json.loads(checkpoint.read_text())['completed_chunks']==1
    assert sibling.read_bytes()==sibling_bytes
    pending,skipped,_=build_jobs([source],output,False,job_max_chars=190,max_chars=40,max_phoneme_chars=40,max_part_minutes=args.max_part_minutes)
    resumed=next(job for job in pending if job.segment_index==1)
    assert (resumed.text_start,resumed.text_end,resumed.render_max_chars)==(jobs[0].text_start,jobs[0].text_end,40)
    assert len(skipped)==1
    checkpoint_bytes=checkpoint.read_bytes()
    with pytest.raises(ResumeCheckpointError,match='changed'):
        execute(replace(resumed,text_start=resumed.text_start+1),source,args,cache[source],monkeypatch)
    assert checkpoint.read_bytes()==checkpoint_bytes
    monkeypatch.setattr(cli_render_flow.OutputPartWriter,'write_audio',original_write)
    assert execute(resumed,source,args,cache[source],monkeypatch)==0
    assert not checkpoint.exists()
    selected=doc.chapters[0].text[jobs[0].text_start:jobs[0].text_end]
    assert ' '.join(' '.join(runtime[before:]).split())==' '.join(selected.split())
    assert sibling.read_bytes()==sibling_bytes


def test_dotted_titles_keep_independent_checkpoints_manifests_and_audio(tmp_path, monkeypatch, runtime):
    from local_tts_renderer.scheduler_jobs import reset_job_for_fresh_run

    source = tmp_path / 'book.epub'
    out = tmp_path / 'out'
    toc = '''<ncx><navMap>
        <navPoint><navLabel><text>Dr. Smith</text></navLabel><content src="../a.xhtml"/></navPoint>
        <navPoint><navLabel><text>Dr. Smith</text></navLabel><content src="../b.xhtml"/></navPoint>
        </navMap></ncx>'''
    text = 'Short. ' + 'Word' * 35 + ' ends here.'
    make_epub(source, {'a.xhtml': f'<p>{text}</p>', 'b.xhtml': '<p>Second.</p>'}, toc)
    monkeypatch.setattr(sys, 'argv', ['batch', '--input', str(source), '--out', str(out),
                        '--job-max-chars', '0', '--warmup-text', '', '--heartbeat-seconds', '0'])
    args = scheduler_args.parse_args()
    jobs, _, caches = build_jobs([source], out, False, job_max_chars=0)
    assert [j.output_name for j in jobs] == ['01-Dr. Smith', '02-Dr. Smith']
    cache = caches[source]
    assert execute(jobs[1], source, args, cache, monkeypatch) == 0
    sibling = out / 'book' / '02-Dr. Smith.json'
    original = sibling.read_bytes()

    # Use a second explicit output name sharing the same prefix before the dot.
    alternate = replace(jobs[1], output_name='01-Dr. Smith-c002')
    assert execute(alternate, source, args, cache, monkeypatch) == 0
    alternate_manifest = out / 'book' / '01-Dr. Smith-c002.json'
    alternate_bytes = alternate_manifest.read_bytes()
    runtime.clear()
    write = cli_render_flow.OutputPartWriter.write_audio

    def interrupt_after_continuation(writer, audio):
        write(writer, audio)
        if len(runtime) == 3:
            cli_render_flow.request_termination()

    with monkeypatch.context() as scoped:
        scoped.setattr(cli_render_flow.OutputPartWriter, 'write_audio', interrupt_after_continuation)
        with pytest.raises(KeyboardInterrupt):
            execute(jobs[0], source, args, cache, scoped)
    checkpoint = out / 'book' / '01-Dr. Smith.resume.json'
    assert json.loads(checkpoint.read_text())['manifest_chunks'][-1]['continues_word'] is True
    assert not (out / 'book' / '01-Dr.resume.json').exists()
    pending, skipped, _ = build_jobs([source], out, False, job_max_chars=0)
    assert [j.chapter_index for j in skipped] == [2]
    assert len(pending) == 1 and pending[0].render_max_chars == 40
    assert execute(pending[0], source, args, cache, monkeypatch) == 0
    assert not checkpoint.exists()
    manifest = out / 'book' / '01-Dr. Smith.json'
    chunks = json.loads(manifest.read_text())['chunks']
    assert runtime == [chunk['text'] for chunk in chunks]
    assert max(map(len, runtime)) <= 40
    assert ''.join(('' if c.get('continues_word') else ' ') + c['text'] for c in chunks).strip() == text
    pending, skipped, _ = build_jobs([source], out, False, job_max_chars=0)
    assert not pending and len(skipped) == 2

    reset_job_for_fresh_run(out, jobs[0])
    assert not manifest.exists()
    assert sibling.read_bytes() == original
    assert alternate_manifest.read_bytes() == alternate_bytes
    assert Path(json.loads(alternate_bytes)['parts'][0]['mp3_path']).is_file()


def test_interrupted_silence_aborts_uncommitted_part(tmp_path, monkeypatch, runtime):
    source, _, args = source_and_args(tmp_path, monkeypatch)
    args.silence_ms = 100
    jobs, _, cache = build_jobs([source], Path(args.output_dir), False, job_max_chars=190,
                                 max_chars=40, max_phoneme_chars=40)
    original_silence = cli_render_flow.OutputPartWriter.write_silence
    def interrupt(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli_render_flow.OutputPartWriter, 'write_silence', interrupt)
    with pytest.raises(KeyboardInterrupt):
        execute(jobs[0], source, args, cache[source], monkeypatch)
    assert not list(Path(args.output_dir).rglob('*.mp3'))
    monkeypatch.setattr(cli_render_flow.OutputPartWriter, 'write_silence', original_silence)
    assert execute(jobs[0], source, args, cache[source], monkeypatch) == 0
