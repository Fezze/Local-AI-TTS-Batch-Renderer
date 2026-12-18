"""Non-destructive diagnostics, recovery, repair and planning."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import pytest

import repair_epub_output as repair
from scripts import doctor
from local_tts_renderer import scheduler_jobs, scheduler_runtime
from local_tts_renderer.sources import SourceChapter
from local_tts_renderer.work_plan_state import preserve_work_plan
from test_scheduler_recovery import context  # noqa: F401


def test_doctor_never_replaces_existing_probes(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor.tempfile, 'gettempdir', lambda: str(tmp_path))
    for name in ('.doctor-write-test', 'local-tts-doctor-probe.tmp'):
        (tmp_path / name).write_text('user data')
    assert doctor.check_paths(tmp_path, tmp_path)[0]
    assert doctor.check_temp_dir()[0]
    assert sorted(p.read_text() for p in tmp_path.iterdir()) == ['user data'] * 2


def test_temp_session_has_exact_pid_and_project(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler_jobs.tempfile, 'gettempdir', lambda: str(tmp_path))
    root, _ = scheduler_jobs.prepare_worker_temp_dirs([])
    marker = json.loads((root / 'owner.json').read_text())
    assert root.name == f'pid-{os.getpid()}'
    assert marker == dict(pid=os.getpid(), project=str(Path.cwd().resolve()))


def test_recovery_script_has_no_project_prefix_or_global_temp_deletion():
    script = Path('scripts/recover-after-abort.ps1').read_text()
    assert '.StartsWith(' not in script
    assert 'Remove-Item -LiteralPath $batchTmpRoot' not in script
    assert 'ExecutablePath -ieq $python' in script and 'CommandLine -match $entry' in script
    assert '$owner.project -ine $projectRootResolved' in script and '$owner.pid -ne $ownerId' in script
    assert 'Get-Process -Id $ownerId' in script


@pytest.mark.skipif(not shutil.which('pwsh'), reason='PowerShell runtime required')
def test_recovery_sessions_with_mocked_process_inventory(tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    sessions = tmp_path / 'local-tts-batch'
    for pid, owner in [(123, project), (124, tmp_path), (125, project)]:
        folder = sessions / f'pid-{pid}'
        folder.mkdir(parents=True)
        (folder / 'owner.json').write_text(json.dumps(dict(pid=pid, project=str(owner))))
    script = r'''
$env:TEMP = $env:TEST_TEMP
$project = Join-Path $env:TEMP 'project'
$executable = Join-Path $project '.venv\Scripts\python.exe'
$created = Get-Date
function Get-CimInstance {
    [pscustomobject]@{ExecutablePath=$executable; CommandLine='python -m local_tts_renderer.cli'; ProcessId=12; CreationDate=$created}
    [pscustomobject]@{ExecutablePath=$executable; CommandLine='python data.py'; ProcessId=13; CreationDate=$created}
    [pscustomobject]@{ExecutablePath=$executable; CommandLine='python C:\sibling\run_tts_batch.py'; ProcessId=15; CreationDate=$created}
    [pscustomobject]@{ExecutablePath=$executable; CommandLine='python .\scripts\launch.py batch check'; ProcessId=16; CreationDate=$created}
    [pscustomobject]@{ExecutablePath=($executable+'2'); CommandLine='python run_tts_batch.py'; ProcessId=14; CreationDate=$created}
}
function Get-Process {
    param($Id)
    if ($Id -in 12,13,14,15,16,125) {
        $mock = [pscustomobject]@{Path=$executable; Id=$Id; StartTime=$created}
        $mock | Add-Member ScriptMethod WaitForExit {}
        $mock
    }
}
function Stop-Process { param($InputObject) Write-Host "Stopped $($InputObject.Id)" }
& ./scripts/recover-after-abort.ps1 -ProjectRoot $project
'''
    result = subprocess.run(['pwsh', '-NoProfile', '-Command', script], text=True,
                            capture_output=True, env={**os.environ, 'TEST_TEMP': str(tmp_path),
                                'XDG_CACHE_HOME': str(tmp_path / 'cache'), 'XDG_CONFIG_HOME': str(tmp_path / 'config'),
                                'HOME': str(tmp_path), 'POWERSHELL_TELEMETRY_OPTOUT': '1'})
    assert result.returncode == 0, result.stderr
    assert [line for line in result.stdout.splitlines() if 'Stopped' in line] == ['Stopped 12', 'Stopped 16']
    assert sorted(p.name for p in sessions.iterdir()) == ['pid-124', 'pid-125']


def test_repair_rejects_ambiguous_or_partial_titles():
    a, b = Path('a'), Path('b')
    assert repair.choose_target('War', [(a, 'war and peace')], set()) is None
    assert repair.choose_target('War', [(a, 'war'), (b, 'war')], {b}) is None
    assert repair.normalize_title('Żółć 2') != repair.normalize_title('Żółć 3')


def test_repair_indexes_actual_parts_and_reports_every_decision(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'mp3/book'
    group = root / 'group'
    group.mkdir(parents=True)
    book = tmp_path / 'book'
    book.mkdir()
    mappings = []
    for i in range(13):
        root_file = root / f'old{i}.mp3'
        root_file.write_bytes(b'source')
        (group / f'01-Title {i}.mp3').write_bytes(b'target')
        (root / f'missing{i}.mp3').touch()
        mappings.append(dict(mp3_path=str(root_file.relative_to(tmp_path)), chapter_titles=[f'Title {i}']))
    (book / 'part.json').write_text(json.dumps(dict(parts=mappings)))
    for name in ('01-Conflict', '02-Conflict'):
        (root / (name + '.mp3')).touch()
    (group / '03-Conflict.mp3').touch()
    monkeypatch.setattr(sys, 'argv', ['repair', '--source-dir', str(root)])
    assert repair.main() == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0]['mappings'] == 13
    assert len(lines[-1]['unmatched_files']) == 15
    assert {line['root']: line['target'] for line in lines[1:-1]} == {
        f'old{i}.mp3': f'group/01-Title {i}.mp3' for i in range(13)}
    assert all(path.read_bytes() == b'target' for path in group.glob('01-*'))


def test_quarantine_preserves_history_and_rolls_back_failed_batch(tmp_path, monkeypatch):
    quarantine = tmp_path / 'quarantine'
    group = tmp_path / 'group'
    group.mkdir()
    a, b = tmp_path / 'a.mp3', tmp_path / 'b.mp3'
    first, second = group / a.name, group / b.name
    first.write_bytes(b'history')
    a.write_bytes(b'original')
    repair.safe_move_replace(a, first, quarantine)
    a.write_bytes(b'newer')
    repair.safe_move_replace(a, first, quarantine)
    assert sorted(p.read_bytes() for p in quarantine.rglob('*.mp3')) == [b'history', b'original']
    a.write_bytes(b'A')
    b.write_bytes(b'B')
    second.write_bytes(b'previous')
    original = {p: p.read_bytes() for p in (a, b, first, second)}
    move = Path.replace

    def fail(path, target):
        if path == b:
            raise OSError('move failed')
        return move(path, target)

    monkeypatch.setattr(Path, 'replace', fail)
    with pytest.raises(OSError, match='move failed'):
        repair.apply_moves([(a, first), (b, second)], quarantine)
    assert all(p.read_bytes() == content for p, content in original.items())


def test_work_plan_check_and_creation_are_serialized(tmp_path):
    ready = threading.Barrier(2)

    def plan(target):
        ready.wait(timeout=5)
        try:
            preserve_work_plan(tmp_path, tmp_path / 'book.md', [SourceChapter('title', 'text')], target)
            return True
        except ValueError as exc:
            assert 'differs' in str(exc)
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(plan, [50, 100])) == [False, True]


@pytest.mark.parametrize('checkpoint', [False, True])
def test_worker_retry_reduces_only_uncommitted_limits(context, monkeypatch, checkpoint):
    limits = []
    args = context['args']
    args.max_retries = 1
    job = context['pending_jobs'][0]
    job.fresh_pending = True
    popen = subprocess.Popen
    commands = []

    def spawn(cmd, **kwargs):
        if cmd[0] != sys.executable:
            return popen(cmd, **kwargs)
        commands.append(cmd)
        limits.append(int(cmd[cmd.index('--max-chars') + 1]))
        if checkpoint:
            (Path(args.output_dir) / job.output_subdir / (job.output_name + '.resume.json')).touch()
        return popen([sys.executable, '-c', 'raise SystemExit(1)' if len(limits) == 1 else 'pass'], **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', spawn)
    scheduler_runtime.run_worker(**context)
    assert context['counters']['done'] == 1 and len(limits) == 2
    assert '--fresh' in commands[0] and '--fresh' not in commands[1]
    assert limits[0] <= args.max_chars
    assert (limits[1] == limits[0]) if checkpoint else (limits[1] < limits[0])
