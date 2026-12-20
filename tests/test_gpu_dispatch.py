"""Worker policy integration checks with no accelerator dependency."""
import io
from dataclasses import replace
import threading
from types import SimpleNamespace
import pytest

from local_tts_renderer import scheduler_runtime as runtime, worker_client
from local_tts_renderer.execution_options import CPU, CUDA
from local_tts_renderer.scheduler_types import WorkerConfig, WorkerStatus
from test_scheduler_recovery import context  # noqa: F401


def gpu(context):
    worker = WorkerConfig('gpu-1', CUDA, 2)
    context['worker'] = worker
    context['statuses'] = {worker.name: WorkerStatus()}
    context['worker_temp_dirs'] = {worker.name: context['worker_temp_dirs']['cpu-1']}
    return worker


def test_fallback_changes_dispatch_and_command(context, monkeypatch):
    worker = gpu(context)
    context["pending_jobs"].append(replace(context["pending_jobs"][0], chapter_index=2))
    calls = []
    def spawn(command, **kw):
        assert context["statuses"][worker.name].active
        calls.append((command, kw['env']))
        return SimpleNamespace(stdout=io.StringIO('[run:provider] CPUExecutionProvider\n'),
                               poll=lambda: 0, wait=lambda timeout: 0, returncode=0)
    monkeypatch.setattr(runtime.subprocess, 'Popen', spawn)
    runtime.run_worker(**context)
    assert worker.provider == CUDA
    assert len(calls) == 2
    assert all(env["ONNX_PROVIDER"] == CUDA for _, env in calls)
    command, env = calls[0]
    assert command.count("--gpu-device-ids") == 1
    assert env["_LOCAL_TTS_BOOTSTRAP_DIR"] == str(context["worker_temp_dirs"][worker.name].parent)
    assert command[command.index('--gpu-device-ids') + 1] == '2'
    assert env['_LOCAL_TTS_GPU_ASSIGNED'] == '1' and env['_LOCAL_TTS_BOOTSTRAP_DIR']
    assert context['counters']['done'] == 2


@pytest.mark.parametrize('active', [True, False])
def test_io_timeout_does_not_trigger_gpu_recovery(context, monkeypatch, active):
    gpu(context)
    context['args'].max_retries = 1
    context['statuses']['cpu-1'] = WorkerStatus()
    attempts = []
    def consume(queue, process, worker, *args):
        worker.device_active = active
        attempts.append(worker.provider)
        if len(attempts) == 1:
            context['args']._scheduler_stop.set()
        return -1, True, False
    context['args']._scheduler_stop = threading.Event()
    monkeypatch.setattr(runtime, '_consume_output', consume)
    monkeypatch.setattr(runtime.subprocess, 'Popen', lambda *a, **kw:
                        SimpleNamespace(stdout=io.StringIO(), poll=lambda: -1))
    runtime.run_worker(**context)
    assert len(attempts) == 1
    assert len(context["pending_jobs"]) == 1 and context["pending_jobs"][0].attempt == 1
    assert (context['statuses']['gpu-1'].idle_since > runtime.time.time()) == active


def test_release_idle_session_outside_lock(context, monkeypatch):
    gpu(context)
    context['pending_jobs'].clear()
    context['counters']['active'] = 1
    args = context['args']
    args.worker_mode = 'persistent'
    args.gpu_idle_release_seconds = 1
    args._scheduler_stop = threading.Event()
    closed = []
    class Client:
        alive = True
        def __init__(self, name):
            pass
        def close(self):
            if self.alive:
                assert not context['scheduler_condition']._is_owned()
                self.alive = False
                closed.append(True)
                args._scheduler_stop.set()
    monkeypatch.setattr(worker_client, 'PersistentClient', Client)
    ticks = iter([0., 2.])
    monkeypatch.setattr(runtime, 'time', SimpleNamespace(monotonic=lambda: next(ticks)))
    runtime.run_worker(**context)
    assert closed == [True]


def test_startup_failure_ends_gpu_warmup(tmp_path, monkeypatch):
    from local_tts_renderer import cli_entry, cli_runtime
    from local_tts_renderer.inference_session import ProviderFailure
    args = cli_runtime.argument_parser().parse_args([])
    model = tmp_path / 'model'
    model.touch()
    monkeypatch.setattr(cli_entry, 'configure_runtime_temp_dir', lambda **_: tmp_path)
    monkeypatch.setattr(cli_entry, 'ensure_model_files', lambda _: (model, model))
    monkeypatch.setattr(cli_entry, 'get_onnxruntime', lambda: SimpleNamespace(get_available_providers=lambda: [CUDA]))
    monkeypatch.setattr(cli_entry, 'configure_onnx_provider', lambda **_: CUDA)
    monkeypatch.setattr(cli_entry, 'get_kokoro_class', lambda: None)
    monkeypatch.setattr(cli_entry, 'create_engine', lambda *_: SimpleNamespace(
        sess=SimpleNamespace(get_providers=lambda: [CUDA])))
    def fail(**kw):
        raise RuntimeError("CUDA error")
    monkeypatch.setattr(cli_entry, 'create_audio_with_retry', fail)
    with pytest.raises(ProviderFailure, match="warmup failed") as failure:
        cli_entry.initialize_session(args, tmp_path)
    assert str(failure.value.__cause__) == "CUDA error"


def test_strict_retry_keeps_gpu(context, monkeypatch):
    gpu(context)
    context['args'].max_retries = 1
    context['args'].gpu_fallback_policy = 'strict'
    context['statuses']['cpu-1'] = WorkerStatus()
    attempts = []

    def choose(jobs, *args):
        if jobs:
            if jobs[0].attempt > 1:
                from local_tts_renderer.scheduler_queue import PendingJobs, select_list
                assert jobs[0].require_gpu
                assert PendingJobs(jobs, 100, False).select(CPU, 999, False) is None
                assert select_list(jobs, CPU, 999, False, 100, False) is None
            attempts.append(jobs[0].preferred_provider)
            return 0
    monkeypatch.setattr(runtime, 'select_next_job', choose)
    monkeypatch.setattr(runtime.subprocess, 'Popen', lambda *a, **kw:
                        SimpleNamespace(stdout=io.StringIO(), poll=lambda: 1, wait=lambda timeout: 1, returncode=1))
    runtime.run_worker(**context)
    assert attempts == [None, CUDA]


def test_unknown_segment_policy_rejected():
    from local_tts_renderer.scheduler_queue import PendingJobs
    with pytest.raises(ValueError, match='segment policy'):
        PendingJobs([], 40, False, 'typo')
