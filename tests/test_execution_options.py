"""Runtime controls and resource ownership without GPU measurements."""
from argparse import ArgumentParser
from types import SimpleNamespace

import pytest

from local_tts_renderer.execution_options import CPU, CUDA, add_options, worker_options
from local_tts_renderer.inference_session import SessionRunner, ProviderFailure
from local_tts_renderer.scheduler_setup import build_worker_configs


def options(*argv):
    parser = ArgumentParser()
    add_options(parser, batch=True)
    return parser.parse_args(argv)


class Options:
    def __init__(self):
        self.entries = {}

    def add_session_config_entry(self, key, value):
        self.entries[key] = value


class Runtime:
    SessionOptions = Options

    def __init__(self, active=CUDA):
        self.active = active
        self.calls = []

    def InferenceSession(self, path, sess_options, providers, enable_fallback):
        assert enable_fallback == 0
        self.calls.append((sess_options, providers))
        provider = CPU if providers == [CPU] else self.active
        return SimpleNamespace(get_providers=lambda: [provider], disable_fallback=lambda: None,
                               run=lambda *_: [provider])


def test_device_mapping_and_shared_sessions():
    workers = build_worker_configs([CUDA, CUDA, CUDA, CPU], (3, 7), True)
    assert [(w.device_id, w.lanes) for w in workers] == [(3, 2), (7, 1), (0, 1)]
    args = options('--gpu-memory-limit-mb', '1500', '--gpu-arena-strategy', 'requested',
                   '--gpu-cudnn-search', 'heuristic', '--gpu-max-workspace', 'off',
                   '--gpu-intra-op-threads', '3')
    child = options(*worker_options(args, workers[0]))
    assert child.gpu_inflight == 2
    assert [w.name for w in workers] == ['gpu-1', 'gpu-2', 'cpu-1']
    second, cpu = [options(*worker_options(args, w)) for w in workers[1:]]
    assert second.gpu_device_ids == (7,) and second.gpu_inflight == 1
    assert cpu.gpu_device_ids == (0,) and cpu.gpu_inflight == 1
    ort = Runtime()
    runner = SessionRunner(ort, 'model', CUDA, child)
    assert runner.run({}) == CUDA
    settings, providers = ort.calls[0]
    assert settings.intra_op_num_threads == 3
    assert settings.entries["session.inter_op.allow_spinning"] == "0"
    assert settings.entries['session.intra_op.allow_spinning'] == '0'
    assert providers == [(CUDA, dict(device_id=3, gpu_mem_limit=1500*1024**2,
                                    arena_extend_strategy='kSameAsRequested',
                                    cudnn_conv_algo_search='HEURISTIC', cudnn_conv_use_max_workspace=0))]


@pytest.mark.parametrize('policy', ['strict', 'retry'])
def test_provider_mismatch_is_not_a_live_gpu(policy):
    with pytest.raises(ProviderFailure):
        SessionRunner(Runtime(CPU), 'model', CUDA, options('--gpu-fallback-policy', policy))


def test_cpu_fallback_on_session_or_execution_failure():
    assert SessionRunner(Runtime(CPU), 'model', CUDA, options()).provider == CPU
    ort = Runtime()
    runner = SessionRunner(ort, 'model', CUDA, options('--cpu-intra-op-threads', '2'))

    def fail(*_):
        raise RuntimeError('execution provider failure')
    runner.session.run = fail
    assert runner.run({}) == CPU
    assert runner.run({}) == CPU
    assert len(ort.calls) == 2 and ort.calls[-1][0].intra_op_num_threads == 2


@pytest.mark.parametrize('flag,value', [('gpu-device-ids', '-1'), ('gpu-device-ids', '0,0'),
                                        ('gpu-inflight', '5'), ('gpu-idle-release-seconds', 'nan'),
                                        ('audio-queue-depth', '0'), ('gpu-memory-limit-mb', '-1')])
def test_bad_controls(flag, value):
    with pytest.raises(SystemExit) as failure:
        options('--' + flag, value)
    assert failure.value.code == 2


def test_bootstrap_scope_per_card(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from local_tts_renderer import inference_session
    held = []
    @contextmanager
    def lock(path, wait):
        held.append(path.name)
        assert wait
        yield
        held.pop()
    monkeypatch.setenv("_LOCAL_TTS_BOOTSTRAP_DIR", str(tmp_path))
    monkeypatch.setattr(inference_session, 'file_lock', lock)
    class Locked(Runtime):
        def InferenceSession(self, *a, **kw):
            assert held == [f"{CUDA}-3.lock"]
            return super().InferenceSession(*a, **kw)
    SessionRunner(Locked(), 'model', CUDA, options('--gpu-device-ids', '3'))
    assert not held


def test_segment_policy_and_warmup():
    from local_tts_renderer.execution_options import warmup
    from local_tts_renderer.scheduler_queue import PendingJobs
    from local_tts_renderer.scheduler_types import ChapterJob
    job = ChapterJob(None, 1, 'Body', 'book', 'one', 55000, 130,
                     output_part_minutes=30, segment_count=3)
    assert PendingJobs([job], 12000, False).select(CPU, 1, True) == 0
    queue = PendingJobs([job], 12000, False, 'budget')
    assert queue.select(CPU, 1, True) is None
    assert queue.select(CPU, 1, False) == 0
    args = options('--warmup-policy', 'long')
    args.warmup_text = 'warm'
    args.worker_mode = 'subprocess'
    assert warmup(args, job) == 'warm'
    job.estimated_chunks = 1
    assert warmup(args, job) == ''


def test_cpu_configuration_skips_cuda_preload(monkeypatch):
    import sys
    from local_tts_renderer import cli_runtime
    monkeypatch.delenv('ONNX_PROVIDER', raising=False)
    monkeypatch.setattr(cli_runtime, '_ORT', None)
    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        get_available_providers=lambda: [CPU, CUDA],
        preload_dlls=lambda **_: pytest.fail("CPU should not preload")))
    assert cli_runtime.configure_onnx_provider([CPU]) == CPU


def test_repeated_windows_copy_denial_uses_remembered_library(monkeypatch, tmp_path):
    import sys
    from local_tts_renderer import cli_runtime
    attempts, loads = [], []

    class Api:
        def __init__(self, library, data_path):
            attempts.append(library)
            raise PermissionError('copy denied')

        @staticmethod
        def _delete(*args):
            pass

        def _delete_win32(self):
            pass

        @staticmethod
        def _shared_library_path(lib):
            return "actual.dll"

    def load(path):
        loads.append(path)
        return SimpleNamespace(espeak_Initialize=lambda *args: 1)
    api = SimpleNamespace(EspeakAPI=Api)
    monkeypatch.setitem(sys.modules, 'phonemizer.backend.espeak', SimpleNamespace(api=api))
    monkeypatch.setattr(cli_runtime, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(cli_runtime, 'ctypes', SimpleNamespace(cdll=SimpleNamespace(LoadLibrary=load)))
    monkeypatch.setattr(cli_runtime, 'tempfile', SimpleNamespace(mkdtemp=lambda: str(tmp_path)))
    monkeypatch.setattr(cli_runtime, 'atexit', SimpleNamespace(register=lambda _: None))
    cli_runtime.enable_windows_espeak_fallback()
    for _ in range(2):
        assert Api('requested.dll', None)._library_path == "actual.dll"
    assert attempts == ['requested.dll']
    assert loads.count('actual.dll') == 2


def test_gpu_threshold_and_effective_caps_are_independent():
    from local_tts_renderer.scheduler_jobs import choose_worker_max_chars
    from local_tts_renderer.execution_options import effective_limit
    args = options('--gpu-large-chapter-threshold', '1234')
    args.max_chars = 1600
    args.gpu_large_chapter_max_chars = 950
    args.gpu_small_chapter_max_chars = 1350
    args.max_phoneme_chars = 450
    worker = build_worker_configs([CUDA])[0]
    limits = [choose_worker_max_chars(worker, SimpleNamespace(
        estimated_chunks=3, estimated_chars=n, attempt=1), args) for n in [1233,1234]]
    assert limits == [1350,950]
    assert [effective_limit(args, cap) for cap in limits] == [450,450]
    args.max_phoneme_chars = 0
    assert [effective_limit(args, cap) for cap in limits] == limits


@pytest.mark.parametrize('error', [ValueError('invalid option'), PermissionError('lock'), RuntimeError('invalid graph')])
def test_initialization_errors_preserve_cause(error):
    ort = Runtime()
    def fail(*args, **kwargs):
        ort.calls.append(kwargs['providers'])
        raise error
    ort.InferenceSession = fail
    with pytest.raises(type(error)) as caught:
        SessionRunner(ort, 'model', CUDA, options())
    assert caught.value is error and len(ort.calls) == 1


def test_cpu_then_cuda_configuration(monkeypatch):
    from local_tts_renderer import cli_runtime
    calls = []
    monkeypatch.delenv('ONNX_PROVIDER', raising=False)
    monkeypatch.setattr(cli_runtime, '_PRELOADED', None)
    monkeypatch.setattr(cli_runtime, '_ORT', SimpleNamespace(
        get_available_providers=lambda: [CPU, CUDA], preload_dlls=lambda **kw: calls.append(kw)))
    assert cli_runtime.configure_onnx_provider([CPU]) == CPU
    assert not calls
    assert cli_runtime.configure_onnx_provider([CUDA]) == CUDA
    assert cli_runtime.configure_onnx_provider([CUDA]) == CUDA
    assert calls == [dict(directory='')]


def test_native_device_range():
    with pytest.raises(SystemExit):
        options('--gpu-device-ids', '2147483648')


def test_failed_cpu_takeover_is_terminal():
    ort = Runtime()
    runner = SessionRunner(ort, 'model', CUDA, options())
    def fail(*args, **kwargs):
        raise RuntimeError('CUDA failure')
    runner.session.run = fail
    ort.InferenceSession = fail
    with pytest.raises(RuntimeError, match='CUDA failure'):
        runner.run({})
    with pytest.raises(RuntimeError, match='CPU session initialization failed'):
        runner.run({})


@pytest.mark.parametrize('flag,value', [
    ('--gpu-workers', '999999999'), ('--cpu-workers', '-1'),
    ('--worker-silence-timeout-seconds', 'nan'), ('--bootstrap-silence-timeout-seconds', 'inf'),
    ('--gpu-recovery-seconds', 'inf')])
def test_invalid_scheduling_options(monkeypatch, flag, value):
    import sys
    from local_tts_renderer.scheduler_args import parse_args
    monkeypatch.setattr(sys, 'argv', ['batch', '--input', 'book.md', '--out', 'out', flag, value])
    with pytest.raises(SystemExit):
        parse_args()


@pytest.mark.parametrize('flag', ['--gpu-memory-limit-mb', '--gpu-intra-op-threads',
                                  '--cpu-intra-op-threads', '--gpu-idle-release-seconds'])
def test_native_limits(flag):
    with pytest.raises(SystemExit):
        options(flag, str(2**64))


def test_real_cuda_audio_matches_library():
    import os
    if os.getenv('LOCAL_TTS_TEST_CUDA') != '1':
        pytest.skip('Requires local assets and CUDA')
    import numpy as np
    from local_tts_renderer import cli_runtime
    from local_tts_renderer.inference_session import create_engine
    args = cli_runtime.argument_parser().parse_args(['--gpu-fallback-policy', 'strict'])
    ort = cli_runtime.get_onnxruntime(preload=True)
    klass = cli_runtime.get_kokoro_class()
    voices = 'models/voices-v1.0.bin'
    engine = create_engine(ort, klass, 'models/kokoro-v1.0.onnx', voices, CUDA, args)
    assert engine.sess.get_providers()[0] == CUDA
    from local_tts_renderer.speech_backend import espeak_options
    reference = klass.from_session(engine.sess, voices, **espeak_options())
    inputs = dict(text='A short sentence.', voice=args.voice, speed=args.speed, lang=args.lang, trim=False)
    for trim in (False, True):
        inputs["trim"] = trim
        expected, rate = reference.create(**inputs)
        actual, actual_rate = engine.create(**inputs)
        assert rate == actual_rate and actual.size > 0
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        assert engine.runner.provider == CUDA
