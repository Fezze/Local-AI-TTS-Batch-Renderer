"""Regression coverage for job startup, process ownership and idle scheduling."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from local_tts_renderer import scheduler_args, scheduler_jobs, scheduler_runtime
from local_tts_renderer.scheduler_process import _ACTIVE_PROCESSES
from local_tts_renderer.scheduler_types import ChapterJob, WorkerConfig, WorkerStatus
from local_tts_renderer.worker_snapshot import SnapshotReader


@pytest.fixture
def context(tmp_path, monkeypatch):
    source = tmp_path / 'book.md'
    source.write_text('# Section\n\n' + 'Simple sentence. ' * 26, encoding='utf-8')
    out = tmp_path / 'out'
    out.mkdir()
    monkeypatch.setattr(sys, 'argv', [
        'batch', '--input', str(source), '--out', str(out), '--worker-mode', 'subprocess',
        '--max-retries', '0', '--serialize-gpu-bootstrap', '--heartbeat-seconds', '0',
        '--max-phoneme-chars', '20', '--warmup-text', '',
    ])
    worker = WorkerConfig('cpu-1', 'CPUExecutionProvider')
    return dict(
        worker=worker, pending_jobs=[ChapterJob(source, 1, 'Section', 'book', '01-Section', 450, 2)],
        args=scheduler_args.parse_args(), runner_log=out / 'runner.jsonl',
        python_exe=Path(sys.executable), script_path=tmp_path / 'unused', total_jobs=1, total_chunks=2,
        statuses={worker.name: WorkerStatus(idle_since=time.time())},
        counters=dict(active=0, done=0, failed=0, completed_chunks=0),
        scheduler_condition=threading.Condition(), batch_started_at=time.time(),
        worker_temp_dirs={worker.name: tmp_path / 'tmp'}, chapter_cache_map={}, gpu_bootstrap_lock=threading.Lock(),
    )


@pytest.mark.parametrize('block', ['job_directory', 'runner_log'])
def test_setup_failure_releases_gpu_lock_and_active_slot(tmp_path, context, block):
    context['worker'] = WorkerConfig('gpu-1', 'CUDAExecutionProvider')
    context['statuses'] = {'gpu-1': WorkerStatus()}
    context['worker_temp_dirs'] = {'gpu-1': tmp_path / 'tmp'}
    blocked = tmp_path / 'out' / 'book' if block == 'job_directory' else context['runner_log']
    if block == 'job_directory':
        blocked.write_text('Occupied', encoding='utf-8')
    else:
        blocked.mkdir()
    scheduler_runtime.run_worker(**context)
    assert not context['gpu_bootstrap_lock'].locked()
    assert context['counters'] == dict(active=0, done=0, failed=1, completed_chunks=0)
    assert not context['statuses']['gpu-1'].active


def test_log_write_failure_reaps_subprocess_before_retry(context, monkeypatch):
    context['args'].max_retries = 1
    real_open, popen = Path.open, subprocess.Popen
    processes, prior_codes = [], []

    class BrokenLog(io.StringIO):
        def write(self, line):
            if 'render begins' in line:
                raise OSError('Simulated job log failure')
            return super().write(line)

    def open_log(path, *args, **kwargs):
        if path.name.endswith('.runner.log') and args[0] == 'a':
            return BrokenLog()
        return real_open(path, *args, **kwargs)

    def spawn(command, **kwargs):
        if command[0] != sys.executable:
            return popen(command, **kwargs)
        if processes:
            prior_codes.append(processes[0].poll())
        script = "import time; print('render begins', flush=True); time.sleep(30)" if not processes else 'pass'
        proc = popen([sys.executable, '-u', '-c', script], **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr(Path, 'open', open_log)
    monkeypatch.setattr(subprocess, 'Popen', spawn)
    try:
        scheduler_runtime.run_worker(**context)
        assert len(prior_codes) == 1 and prior_codes[0] is not None
        assert all(p.poll() is not None for p in processes)
        assert all(p.stdout.closed for p in processes)
        assert 'cpu-1' not in _ACTIVE_PROCESSES
        assert context['counters']['done'] == 1
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)


def test_stuck_child_is_killed_and_waited_for(monkeypatch):
    signals = []
    monkeypatch.setattr(scheduler_runtime, 'terminate_process_tree',
                        lambda process, force: signals.append(force))

    class StuckProcess:
        def poll(self):
            return None

        def wait(self, timeout):
            if not signals[-1]:
                raise subprocess.TimeoutExpired('worker', timeout)
            signals.append('reaped')

    scheduler_runtime._stop_and_wait(StuckProcess())
    assert signals == [False, True, 'reaped']


def test_cpu_wakes_without_gpu_notification(context, monkeypatch):
    context['statuses']['gpu-1'] = WorkerStatus(active=True)
    context['counters']['active'] = 1
    stop = context['args']._scheduler_stop = threading.Event()
    monkeypatch.setattr(scheduler_jobs, 'CPU_IDLE_STEP_SECONDS', 0.15)
    selected = threading.Event()
    calls = []

    def select(*args):
        index = scheduler_jobs.select_next_job(*args)
        calls.append(index)
        if index is not None:
            stop.set()
            selected.set()
        return index

    monkeypatch.setattr(scheduler_runtime, 'select_next_job', select)
    context['statuses']['cpu-1'].idle_since = 0.0
    thread = threading.Thread(target=scheduler_runtime.run_worker, kwargs=context, daemon=True)
    thread.start()
    try:
        assert selected.wait(3)
        assert calls[0] is None and calls[-1] == 0
        assert len(calls) < 10
    finally:
        stop.set()
        with context['scheduler_condition']:
            context['scheduler_condition'].notify_all()
        thread.join(3)
    assert not thread.is_alive()
    assert context['counters']['active'] == 1
    assert len(context['pending_jobs']) == 1


@pytest.mark.parametrize('fresh', [False, True])
@pytest.mark.parametrize('corruption', [b'{', b'{}', b'\xff', b'{"version": 1, "document": {}}'])
def test_replan_repairs_snapshot_without_rewriting_valid_copy(tmp_path, context, monkeypatch, corruption, fresh):
    source = context['pending_jobs'][0].source_path

    def plan():
        jobs, _, _ = scheduler_jobs.build_jobs([source], tmp_path / 'out', fresh)
        return Path(jobs[0].document_snapshot)

    path = plan()
    original = path.read_bytes()
    path.write_bytes(corruption)
    assert plan() == path and path.read_bytes() == original
    assert SnapshotReader().load(path, source).chapters
    monkeypatch.setattr('local_tts_renderer.worker_snapshot.write_json_atomic',
                        lambda *_: pytest.fail('Valid snapshot was rewritten'))
    assert plan() == path


SYNTHETIC_SESSION = """
import sys, time
from types import SimpleNamespace
import numpy as np
from local_tts_renderer import cli_entry, cli_render_flow, worker_server
def initialize(*args):
    return SimpleNamespace(sess=SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'])), {}
def synthesize(**kw):
    time.sleep(0.08)
    return [np.zeros(2400, dtype=np.float32)], 24000
cli_entry.initialize_session = initialize
cli_render_flow.CREATE_AUDIO_WITH_RETRY = synthesize
"""


@pytest.mark.parametrize('mode', ['subprocess', 'persistent'])
def test_fast_chunks_keep_progress_watchdog_alive(context, monkeypatch, mode):
    args = context['args']
    args.worker_mode = mode
    args.worker_progress_timeout_seconds = 0.8
    source = context['pending_jobs'][0].source_path
    jobs, _, caches = scheduler_jobs.build_jobs([source], Path(args.output_dir), False)
    context.update(pending_jobs=jobs, chapter_cache_map=caches)
    popen = subprocess.Popen

    def spawn(command, **kwargs):
        if command[0] != sys.executable:
            return popen(command, **kwargs)
        entry = 'worker_server.main()' if mode == 'persistent' else 'sys.exit(cli_entry.main())'
        return popen([sys.executable, '-u', '-c', SYNTHETIC_SESSION + entry, *command[4:]], **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', spawn)
    scheduler_runtime.run_worker(**context)
    events = [json.loads(line) for line in context['runner_log'].read_text(encoding='utf-8').splitlines()]
    assert not [event for event in events if event['event'] == 'timeout']
    assert context['counters']['done'] == 1
    log = Path(events[0]['log']).read_text(encoding='utf-8')
    assert log.count('chunk_time=') == 26


@pytest.mark.skipif(os.name == 'nt', reason='POSIX signal delivery')
@pytest.mark.parametrize('persistent', [False, True])
def test_sigterm_during_model_init_never_starts_synthesis(tmp_path, context, persistent):
    source = context['pending_jobs'][0].source_path
    script = SYNTHETIC_SESSION + """
import signal
original = initialize
def interrupt(*args):
    signal.raise_signal(signal.SIGTERM)
    assert cli_render_flow.TERMINATION_REQUESTED.is_set()
    return original()
cli_entry.initialize_session = interrupt
"""
    argv = ['--input', str(source), '--out', str(tmp_path / 'out'), '--chapter-index', '1']
    script += 'worker_server.main()' if persistent else '''
try:
    sys.exit(cli_entry.main())
except KeyboardInterrupt:
    sys.exit(130)
'''
    cmd = [sys.executable, '-u', '-c', script]
    if not persistent:
        cmd.extend(argv)
    jobs, _, _ = scheduler_jobs.build_jobs([source], tmp_path / 'out', False)
    payload = dict(command='render', argv=argv, job_id='one', attempt=1, snapshot=jobs[0].document_snapshot)
    proc = subprocess.run(cmd, input=json.dumps(payload) + '\n', text=True, capture_output=True, timeout=15,
                          env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1] / 'src')})
    if persistent:
        event = json.loads(proc.stdout.splitlines()[-1])
        assert event['event'] == 'error' and event['returncode'] == 130
    else:
        assert proc.returncode == 130, proc.stderr
    assert '[run:render] start' not in proc.stdout
    assert not list(tmp_path.rglob('*.mp3'))


def test_unconfirmed_exit_blocks_retry_and_keeps_process_registered(context, monkeypatch):
    context['args'].max_retries = 2
    attempts = []

    class UnresponsiveProcess:
        pid = 12345
        returncode = None
        stdout = io.StringIO()

        def poll(self):
            return None

        def wait(self, timeout):
            raise subprocess.TimeoutExpired('worker', timeout)

    def spawn(*args, **kwargs):
        attempts.append(UnresponsiveProcess())
        return attempts[-1]

    def fail_reader(*args):
        raise OSError('Reader failed')

    monkeypatch.setattr(subprocess, 'Popen', spawn)
    monkeypatch.setattr(scheduler_runtime, 'start_stdout_reader', fail_reader)
    monkeypatch.setattr(scheduler_runtime, 'terminate_process_tree', lambda *a, **kw: None)
    try:
        scheduler_runtime.run_worker(**context)
        assert len(attempts) == 1
        assert _ACTIVE_PROCESSES['cpu-1'] is attempts[0]
        assert context['counters']['active'] == 0
        assert context['counters']['failed'] == 1
    finally:
        scheduler_runtime.unregister_process('cpu-1')
