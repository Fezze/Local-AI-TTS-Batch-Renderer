import json
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def builder():
    errors = []
    for candidate in dict.fromkeys(filter(None, [sys.executable, shutil.which("python")])):
        result = subprocess.run([candidate, "-c", "import setuptools, wheel, pip"],
                                text=True, capture_output=True, timeout=30)
        if not result.returncode:
            return candidate
        errors.append(f"{candidate}: {result.stderr}")
    pytest.fail("\n".join(errors))


@pytest.mark.parametrize('editable', [False, True])
def test_installed_commands_and_worker_without_repository_scripts(tmp_path, editable, builder):
    project = tmp_path / 'package'
    shutil.copytree(ROOT / 'src', project / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.egg-info'))
    for name in ['pyproject.toml', 'requirements.txt']:
        shutil.copy(ROOT / name, project / name)
    wheels = tmp_path / 'wheels'
    wheels.mkdir()
    method = 'build_editable' if editable else 'build_wheel'
    if not editable:
        from tarfile import open as open_tar
        subprocess.run([builder, '-c', f'from setuptools.build_meta import build_sdist; build_sdist({str(wheels)!r})'],
                       cwd=project, check=True, timeout=60, capture_output=True)
        archive, = wheels.glob('*.tar.gz')
        with open_tar(archive) as tar:
            tar.extractall(tmp_path / 'sdist', filter='data')
        project, = (tmp_path / 'sdist').iterdir()
        assert (project / 'requirements.txt').is_file()
    subprocess.run([builder, '-c', f'from setuptools.build_meta import {method}; {method}({str(wheels)!r})'], cwd=project, check=True, capture_output=True, timeout=90)
    wheel, = wheels.glob("*.whl")
    assert wheel.name.endswith("-none-any.whl")
    venv = tmp_path / 'installed'
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(venv)], check=True, timeout=60)
    python = venv / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    subprocess.run([builder, '-m', 'pip', '--python', str(python), 'install', '--no-index', '--no-deps', str(wheel)], check=True, capture_output=True, timeout=90)
    # Reuse already installed runtime dependencies; no downloads or real GPU inference.
    env = {key: value for key, value in os.environ.items() if not key.startswith('PYTHON')}
    target_site = subprocess.check_output([str(python), '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True, timeout=30).strip()
    assert Path(target_site).resolve().is_relative_to(venv.resolve())
    Path(target_site, 'test-runtime-deps.pth').write_text('\n'.join(site.getsitepackages()) + '\n', encoding='utf-8')
    origin = subprocess.check_output(
        [str(python), '-c', 'import local_tts_renderer as package; print(package.__file__)'],
        cwd=tmp_path, env=env, text=True, timeout=30).strip()
    expected = project / 'src' if editable else Path(target_site)
    assert Path(origin).resolve() == (expected / 'local_tts_renderer' / '__init__.py').resolve()
    for command in ['local-tts-render', 'local-tts-batch']:
        executable = venv / ('Scripts' if os.name == 'nt' else 'bin') / (command + ('.exe' if os.name == 'nt' else ''))
        result = subprocess.run([str(executable), '--help'], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert '--input' in result.stdout
        assert ('--gpu-workers' in result.stdout) == (command == 'local-tts-batch')
    script = '''import json, sys
from pathlib import Path
from local_tts_renderer.scheduler_args import parse_args
from local_tts_renderer.scheduler_jobs import build_worker_command
from local_tts_renderer.scheduler_types import ChapterJob, WorkerConfig
from local_tts_renderer.synthesis import Synthesis
sys.argv = ['batch', '--input', 'book.md', '--gpu-intra-op-threads', '3']
args = parse_args()
job = ChapterJob(Path('book.md'), 1, 'Intro', 'book', '01-Intro', 10, 1)
command = build_worker_command(Path(sys.executable), Path('missing/md_to_audio.py'), args, job.source_path, job, 100, None, worker=WorkerConfig('gpu-1', 'CUDAExecutionProvider', 2))
print(json.dumps(command + ['--list-chapters']))
'''
    command = json.loads(subprocess.check_output([str(python), '-c', script], cwd=tmp_path, env=env, text=True, timeout=30))
    assert command[command.index('--gpu-device-ids') + 1] == '2'
    assert command[command.index('--gpu-intra-op-threads') + 1] == '3'
    assert Path(command[0]) == python
    assert command[1:4] == ['-u', '-m', 'local_tts_renderer.cli']
    (tmp_path / 'book.md').write_text('# Intro\nA test paragraph.\n')
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'Intro' in result.stdout
    result = subprocess.run([str(python), '-m', 'local_tts_renderer.worker_server'],
                            input='{"command":"shutdown"}\n', cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ''
    # Exercise two protocol tasks in the installed package with a synthetic session.
    protocol_script = """import sys
from pathlib import Path
from types import SimpleNamespace
from local_tts_renderer import cli_entry, worker_server
cli_entry.initialize_session = lambda *a: (SimpleNamespace(sess=SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'])), {})
def render(args, *, runtime, source_document):
    assert source_document.chapters[0].title == "Intro"
    assert runtime[0].sess.get_providers() == ["CPUExecutionProvider"]
    assert args.output_name in ("part0", "part1")
    return 0
cli_entry.main = render
worker_server.main()
"""
    snapshot_script = """from pathlib import Path
from local_tts_renderer.sources import load_source
from local_tts_renderer.worker_snapshot import save_snapshot
print(save_snapshot(Path('snapshots'), load_source(Path('book.md').resolve()), markdown=(False, 0, 0)))
"""
    snapshot = subprocess.check_output([str(python), '-c', snapshot_script], cwd=tmp_path, env=env, text=True, timeout=30).strip()
    payload = ''.join(json.dumps(dict(command='render', job_id=str(i), attempt=1,
                      snapshot=snapshot, argv=['--input', 'book.md', '--out', 'audio', '--output-name', f'part{i}'])) + '\n' for i in range(2))
    result = subprocess.run([str(python), '-c', protocol_script], input=payload, cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    events = [json.loads(line) for line in result.stdout.splitlines()]
    assert [(e['job_id'], e['attempt'], e['event']) for e in events if e['event'] != 'progress'] == [
        (str(i), 1, kind) for i in range(2) for kind in ('ready', 'result')]
    assert len({e['pid'] for e in events if e['event'] == 'ready'}) == 1
    assert [e['returncode'] for e in events if e['event']=='result'] == [0, 0]
    assert [e.get('reused', False) for e in events if e['event']=='ready'] == [False, True]
    metadata = subprocess.check_output([str(python), '-c', 'from importlib.metadata import requires; print("\\n".join(requires("local-tts-renderer")))'], cwd=tmp_path, env=env, text=True, timeout=30)
    assert 'kokoro-onnx==0.4.7' in metadata
    assert 'onnxruntime-gpu==1.24.4' in metadata
