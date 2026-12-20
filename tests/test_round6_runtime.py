"""Regression cases for session ownership, scheduler routing and the output stream."""
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from local_tts_renderer import cli_runtime, execution_options, scheduler_args, scheduler_runtime
from local_tts_renderer.cli_part_writer import OutputPartWriter
from local_tts_renderer.execution_options import CPU, CUDA
from local_tts_renderer.inference_session import ProviderFailure, SessionRunner, create_engine
from local_tts_renderer.scheduler_types import WorkerConfig, WorkerStatus
from local_tts_renderer.worker_client import TaskProcess
from local_tts_renderer.worker_session import Heartbeat, WorkerArguments
from test_execution_options import Runtime, options
from test_scheduler_recovery import context  # noqa: F401


@pytest.mark.parametrize('fails', [False, True])
def test_shared_session_creates_one_cpu_replacement(fails):
    class EPFail(Exception):
        pass

    gate = threading.Barrier(2, timeout=5)
    runtime = Runtime()
    runner = SessionRunner(runtime, "model", CUDA, options())
    calls = []
    original = runtime.InferenceSession

    def fail(*args):
        gate.wait()
        raise EPFail("provider unavailable")

    def replace(*args, **kwargs):
        calls.append(kwargs["providers"])
        if fails:
            raise RuntimeError("CPU failed")
        return original(*args, **kwargs)

    runner.session.run = fail
    runtime.InferenceSession = replace
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(runner.run, {}) for _ in range(2)]
        for job in jobs:
            if fails:
                with pytest.raises(RuntimeError, match="CPU failed"):
                    job.result(timeout=10)
            else:
                assert job.result(timeout=10) == CPU
    assert runner.active == 0
    assert calls == [[CPU]]


def test_device_mismatch_and_disable_fallback():
    disabled = []

    class WrongDevice(Runtime):
        def InferenceSession(self, *args, **kwargs):
            session = super().InferenceSession(*args, **kwargs)
            session.get_provider_options = lambda: {CUDA: {"device_id": "1"}}
            session.disable_fallback = lambda: disabled.append(True)
            return session

    with pytest.raises(ProviderFailure, match="device 1"):
        SessionRunner(WrongDevice(), "model", CUDA, options("--gpu-fallback-policy", "strict"))
    assert disabled == [True]


def test_invalid_speed_never_opens_model_or_mutates_args():
    runtime = Runtime()
    args = SimpleNamespace(speed=3)
    with pytest.raises(ValueError, match="Speed"):
        create_engine(runtime, SimpleNamespace(from_session=None), "model", "voices", CUDA, args)
    assert not runtime.calls and vars(args) == {"speed": 3}


@pytest.mark.parametrize("line, expected", [
    ("[run:bootstrap] creating kokoro session...", False),
    ("[run:device] inactive", False),
    ("[run:device] active", True),
    ("[run:device] idle", False)])
def test_device_state_from_monitor(context, line, expected):
    worker = WorkerConfig("gpu-1", CUDA, device_active=line.endswith("idle"))
    job = context["pending_jobs"][0]
    task = TaskProcess(SimpleNamespace(process=SimpleNamespace(pid=1)), job)
    task.lines.put(line + "\n")
    task.finish(0)
    scheduler_runtime._monitor_process(task, worker, job, context["args"], io.StringIO(),
        lambda *_: None, {worker.name: WorkerStatus()}, context["scheduler_condition"],
        0, "spawn", True, None)
    assert worker.device_active is expected


def test_heartbeat_cancel_while_output_blocked():
    timer = Heartbeat()
    running, release = threading.Event(), threading.Event()
    def slow_output():
        running.set()
        release.wait(5)
    try:
        timer.schedule(.001, slow_output)
        assert running.wait(3)
        with pytest.raises(RuntimeError):
            timer.schedule(.1, lambda: None)
        with ThreadPoolExecutor(1) as pool:
            pool.submit(timer.set).result(timeout=2)
    finally:
        release.set()
        timer.close()
    assert not timer.thread.is_alive()


def test_worker_template_owns_mutable_arguments():
    template = WorkerArguments()
    argv = ["--input", "original.md", "--max-chars", "100"]
    def parse():
        return template.parse(argv, lambda: cli_runtime.argument_parser().parse_args(argv))
    parse().input.clear()
    assert parse().input == ["original.md"]


@pytest.mark.parametrize("flag,value", [
    ("--voice", "  "), ("--cpu-worker-max-chars", "0"), ("--max-retries", "-1"),
    ("--max-chapter-chars", "-1"), ("--cpu-max-chars", "-1"),
    ("--gpu-large-chapter-max-chars", "-1"), ("--gpu-small-chapter-max-chars", "0"),
    ("--heartbeat-seconds", "nan")])
def test_scheduler_rejects_invalid_values(flag, value, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["batch", "--input", "book.md", flag, value])
    with pytest.raises(SystemExit) as error:
        scheduler_args.parse_args()
    assert error.value.code == 2 and flag in capsys.readouterr().err


def test_clean_worker_environment(context, monkeypatch, tmp_path):
    keys = ("LOCAL_TTS_DEBUG", "_LOCAL_TTS_VERIFIED_ASSETS", "LOCAL_TTS_REPORT_EACH_CHUNK",
            "_LOCAL_TTS_GPU_ASSIGNED", "_LOCAL_TTS_BOOTSTRAP_DIR")
    for key in keys:
        monkeypatch.setenv(key, "obsolete")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["src", "other", "src"]))
    env = execution_options.worker_environment(context["args"], context["worker"], tmp_path, "src")
    assert env["PYTHONPATH"].split(os.pathsep) == ["src", "other"]
    assert not set(keys).intersection(env)


@pytest.mark.parametrize("mode, chunks, enabled", [
    ("persistent", 1, True), ("subprocess", 3, False), ("subprocess", 4, True)])
def test_warmup_threshold(mode, chunks, enabled):
    args = SimpleNamespace(warmup_text="prepare", warmup_policy="long", worker_mode=mode)
    assert bool(execution_options.warmup(args, SimpleNamespace(estimated_chunks=chunks))) == enabled


def test_pcm_strides_growth_silence_and_wav():
    writer = OutputPartWriter.__new__(OutputPartWriter)
    writer.encoder = SimpleNamespace(encode=lambda data: data)
    writer.mp3_handle = io.BytesIO()
    wav = []
    writer.wav_file = SimpleNamespace(write=lambda samples: wav.append(samples.copy()))
    writer.samples_written = 0
    writer.sample_rate = 24000
    data = np.array([-2, -1, -.5, 0, 1 / 32767, .25, .5, 1, 1.5], dtype=np.float32)
    writer.write_audio(data[::2])
    writer.write_audio(data[::-1])
    writer.write_silence(131075)
    expected = np.concatenate([data[::2], data[::-1], np.zeros(131075, dtype=np.float32)])
    np.testing.assert_array_equal(np.concatenate(wav), expected)
    assert max(map(len, wav)) <= 65536
    assert writer.samples_written == len(expected)
    assert writer.mp3_handle.getvalue() == (np.clip(expected, -1, 1) * 32767).astype(np.int16).tobytes()
    assert not writer._silence(3).flags.writeable


def test_replace_owned_tags_only(tmp_path):
    from mutagen.id3 import ID3, COMM
    from local_tts_renderer.cli_audio_utils import write_mp3_tags
    from local_tts_renderer.cli_models import AudioMetadata
    path = tmp_path / "book.mp3"
    path.write_bytes(b"audio")
    tags = ID3()
    tags.add(COMM(encoding=3, lang="pol", desc="notes", text="Uwagi"))
    tags.save(path)
    write_mp3_tags(path, "Café", 1, AudioMetadata(source_title="Book", author="Writer", publisher="Press",
                                                   published_date="2024-02-29"))
    first = ID3(path)
    assert str(first["TIT2"]) == "Café" and str(first["TDRC"]) == "2024-02-29"
    write_mp3_tags(path, "Second", 2, AudioMetadata(source_title=""))
    second = ID3(path)
    assert not {"TPE1", "TPE2", "TPUB", "TDRC", "COMM:source:eng"}.intersection(second)
    assert second["COMM:notes:pol"].text == ["Uwagi"]


def test_runtime_check_rejects_cpu_shadow(monkeypatch):
    from scripts import check_runtime
    fake = SimpleNamespace(__file__=str(Path(sys.prefix) / "ort.py"), __version__="1",
                           get_available_providers=lambda: [CPU])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    monkeypatch.setattr(check_runtime, "version", lambda _: "1")
    assert check_runtime.main() == 1
    fake.get_available_providers = lambda: [CUDA, CPU]
    assert check_runtime.main() == 0


def test_snapshot_mismatch_rejected_before_model_load(tmp_path, monkeypatch):
    import json
    from local_tts_renderer import worker_server
    from local_tts_renderer.sources import load_source
    from local_tts_renderer.worker_snapshot import save_snapshot

    source = tmp_path / "source.md"
    source.write_text("# Chapter\nTest input.")
    path = save_snapshot(tmp_path, load_source(source), markdown=(False, 0, 0))
    attempts = []
    monkeypatch.setattr(worker_server.cli_entry, "initialize_session", lambda *_: attempts.append(1))
    command = dict(command="render", job_id="one", attempt=1, snapshot=str(path),
                   argv=["--input", str(source), "--out", str(tmp_path), "--md-single-chapter"])
    out = io.StringIO()
    worker_server.serve([json.dumps(command)], out)
    result = json.loads(out.getvalue())
    assert not attempts and result["event"] == "error" and "Markdown settings" in result["error"]


def test_device_messages_only_inside_lock(monkeypatch, tmp_path):
    from contextlib import contextmanager
    from local_tts_renderer import inference_session
    events = []
    @contextmanager
    def admission(path, wait):
        events.append(("acquired", path.name))
        try:
            yield
        finally:
            events.append(("released", path.name))

    monkeypatch.setattr(inference_session, "file_lock", admission)
    monkeypatch.setenv("_LOCAL_TTS_BOOTSTRAP_DIR", str(tmp_path))
    monkeypatch.setattr(inference_session, "print", lambda line, **_: events.append(line), raising=False)
    runtime = Runtime()
    def fail(*args, **kwargs):
        raise ValueError("invalid model")
    runtime.InferenceSession = fail
    for device in (0, 1):
        with pytest.raises(ValueError, match="invalid model"):
            SessionRunner(runtime, "model", CUDA, options("--gpu-device-ids", str(device)))
        name = f"{CUDA}-{device}.lock"
        assert events[-4:] == [("acquired", name), "[run:device] active", "[run:device] idle",
                              ("released", name)]


def test_strict_provider_rejects_another_accelerator(monkeypatch, tmp_path):
    from local_tts_renderer import cli_entry

    args = cli_runtime.argument_parser().parse_args(["--providers", CUDA, "--gpu-fallback-policy", "strict"])
    monkeypatch.delenv("ONNX_PROVIDER", raising=False)
    monkeypatch.setattr(cli_entry, "configure_runtime_temp_dir", lambda **_: tmp_path)
    monkeypatch.setattr(cli_entry, "ensure_model_files", lambda _: (tmp_path, tmp_path))
    monkeypatch.setattr(cli_entry, "configure_onnx_provider", lambda **_: "DmlExecutionProvider")
    with pytest.raises(ProviderFailure, match="DmlExecutionProvider"):
        cli_entry.initialize_session(args, tmp_path)


@pytest.mark.skipif(os.getenv("LOCAL_TTS_TEST_CUDA") != "1", reason="Local CUDA and model assets required")
def test_persistent_cuda_render(tmp_path):
    import json
    import subprocess
    from local_tts_renderer.audio_integrity import digest_file

    source = tmp_path / "book.md"
    source.write_text("# First\nA short sentence.\n\n# Second\nAnother sentence.\n")
    output = tmp_path / "out"
    result = subprocess.run([sys.executable, "run_tts_batch.py", "--input", str(source),
        "--out", str(output), "--gpu-workers", "2", "--cpu-workers", "0",
        "--gpu-session-mode", "shared", "--gpu-fallback-policy", "strict",
        "--providers", CUDA, "--worker-mode", "persistent", "--no-console-controls",
        "--max-retries", "0"], capture_output=True, text=True, timeout=180,
        env={k: v for k, v in os.environ.items() if k != "ONNX_PROVIDER"})
    assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-500:]
    parts = []
    for path in output.rglob("*.json"):
        if ".cache" in path.parts:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "chunks" in data:
            parts.extend(data["parts"])
    assert len(parts) == 2
    for part in parts:
        assert part["mp3_sha256"] == digest_file(Path(part["mp3_path"]))
    events = [json.loads(line.split("] ", 1)[1]) for path in output.rglob("*.runner.log")
              for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("[run:worker-ready] ")]
    assert len(events) == 2 and events[1].get("reused") != events[0].get("reused")
    assert len({event["pid"] for event in events}) == 1
    assert all(event["providers"][0] == CUDA for event in events)


@pytest.mark.parametrize("has_primary", [True, False])
def test_cleanup_preserves_cause_and_drains_every_resource(has_primary):
    from local_tts_renderer.cli_render_flow import _release_render_resources
    events = []
    def fail():
        events.append("abort")
        raise OSError("abort failed")
    def close():
        events.append("close")
        raise RuntimeError("close failed")
    args = (SimpleNamespace(abort=fail), SimpleNamespace(close=close),
            SimpleNamespace(set=lambda: events.append("stop")),
            SimpleNamespace(join=lambda _: events.append("join")))
    if has_primary:
        primary = ValueError("original")
        _release_render_resources(primary, *args)
        assert len(primary.__notes__) == 2
    else:
        with pytest.raises(OSError, match="abort failed") as first:
            _release_render_resources(None, *args)
        assert "close failed" in first.value.__notes__[0]
    assert events == ["stop", "abort", "close", "join"]


def test_long_espeak_path_uses_same_data_in_real_short_directory(tmp_path, monkeypatch):
    import espeakng_loader
    import shutil
    from local_tts_renderer.speech_backend import espeak_options, _short_data_directory

    original = Path(espeakng_loader.get_data_path())
    source = tmp_path / ("long-installation-" * 9) / "espeak-ng-data"
    shutil.copytree(original, source)
    monkeypatch.setattr(espeakng_loader, "get_data_path", lambda: source)
    try:
        target = Path(espeak_options()["espeak_config"].data_path)
        assert target == target.resolve()
        assert len(os.fsencode(target)) <= 120
        assert target != source and target.name == "espeak-ng-data"
        assert (target / "phontab").read_bytes() == (original / "phontab").read_bytes()
        assert espeak_options()["espeak_config"].data_path == str(target)
    finally:
        _short_data_directory.cache_clear()


def test_retired_cpu_worker_is_not_a_retry_target(context):
    job = context["pending_jobs"][0]
    worker = WorkerConfig("gpu-1", CUDA)
    statuses = {"gpu-1": WorkerStatus(), "cpu-1": WorkerStatus(retired=True),
                "gpu-2": WorkerStatus(cpu_fallback=True)}
    assert scheduler_runtime._resolve_retry_route(job, worker, statuses, provider_failed=True) == (CUDA, False)
    statuses["cpu-2"] = WorkerStatus()
    assert scheduler_runtime._resolve_retry_route(job, worker, statuses, provider_failed=True) == (CPU, True)


def test_cpu_bootstrap_is_outside_device_interval(monkeypatch):
    from local_tts_renderer import inference_session
    events = []
    monkeypatch.setattr(inference_session, "print", lambda value, **kw: events.append(value), raising=False)
    runtime = Runtime()
    runner = SessionRunner(runtime, "model", CUDA, options())
    events.clear()
    original = runtime.InferenceSession
    def replace(*args, **kwargs):
        assert runner.active == 0
        events.append("cpu")
        return original(*args, **kwargs)
    def fail(*args):
        raise RuntimeError("CUDA failure")
    runner.session.run = fail
    runtime.InferenceSession = replace
    assert runner.run({}) == CPU
    assert events[:2] == ["[run:device] active", "[run:device] idle"]
    assert events.index("cpu") < events.index("[run:provider] CPUExecutionProvider")


@pytest.mark.parametrize("arg", ["0.49", "2.1", "nan", "inf"])
def test_speed_rejected_before_bootstrap(arg, monkeypatch):
    argv = ["--input", "book.md", "--speed", arg]
    monkeypatch.setattr(sys, "argv", ["batch", *argv])
    for parse in (scheduler_args.parse_args, cli_runtime.parse_args):
        with pytest.raises(SystemExit) as error:
            parse()
        assert error.value.code == 2


def test_legacy_engine_cannot_ignore_explicit_gpu_selection():
    with pytest.raises(ProviderFailure, match="from_session"):
        create_engine(Runtime(), object, "model", "voices", CUDA, options("--gpu-device-ids", "2"))


def test_text_error_has_chunk_identity(monkeypatch):
    from local_tts_renderer import cli_render_flow
    def fail(**kwargs):
        raise ValueError("No audio produced for this text")
    monkeypatch.setattr(cli_render_flow, "CREATE_AUDIO_WITH_RETRY", fail)
    with pytest.raises(ValueError) as exc:
        cli_render_flow.synthesize_chunk(None, SimpleNamespace(index=27, text=""), "v", 1, "en-us", "off")
    assert "chunk 27" in exc.value.__notes__[0]


def test_unbound_snapshot_is_rejected_in_persistent_mode(tmp_path, monkeypatch):
    import json
    from local_tts_renderer import worker_server
    from local_tts_renderer.sources import load_source
    from local_tts_renderer.worker_snapshot import save_snapshot
    source = tmp_path / "doc.md"
    source.write_text("# Chapter\nSome text.")
    snapshot = save_snapshot(tmp_path, load_source(source))
    monkeypatch.setattr(worker_server.cli_entry, "initialize_session",
                        lambda *_: pytest.fail("Unbound snapshot reached model initialization"))
    out = io.StringIO()
    command = dict(command="render", job_id="doc", attempt=1, snapshot=str(snapshot),
                   argv=["--input", str(source), "--out", str(tmp_path)])
    worker_server.serve([json.dumps(command)], out)
    result = json.loads(out.getvalue())
    assert result["event"] == "error" and "Markdown settings" in result["error"]


@pytest.mark.parametrize("flag,value", [("--gpu-device-ids", "2,2"), ("--gpu-inflight", "0"),
                                         ("--speed", "nan"), ("--voice", "")])
def test_bootstrap_validates_before_download(monkeypatch, flag, value):
    from scripts import bootstrap_models
    monkeypatch.setattr(bootstrap_models, "ensure_model_files", lambda *_: pytest.fail("unexpected download"))
    with pytest.raises(SystemExit) as exc:
        bootstrap_models.main([flag, value])
    assert exc.value.code == 2


def test_default_arena_and_spinning():
    runtime = Runtime()
    SessionRunner(runtime, "model", CUDA, options("--ort-spinning", "on"))
    settings, providers = runtime.calls[0]
    assert settings.entries == {}
    config = providers[0][1]
    assert "gpu_mem_limit" not in config
    assert config["arena_extend_strategy"] == "kNextPowerOfTwo"


def test_short_segment_policy_matches_list_and_heap(context):
    from local_tts_renderer.scheduler_queue import PendingJobs, select_list
    job = context["pending_jobs"][0]
    job.segment_count, job.estimated_chunks, job.chapter_title = 2, 5, "Introduction"
    queue = PendingJobs([job], 1000, True, "budget")
    for active, budget, expected in [(True, 1, None), (True, 5, 0), (False, 1, 0)]:
        assert queue.select(CPU, budget, active) == expected
        assert select_list([job], CPU, budget, active, 1000, True, "budget") == expected


def test_persistent_ready_to_cpu_demotes_active_status(context):
    from local_tts_renderer.scheduler_queue import PendingJobs
    worker = WorkerConfig("gpu-1", CUDA)
    job = context["pending_jobs"][0]
    task = TaskProcess(SimpleNamespace(process=SimpleNamespace(pid=1)), job)
    task.ready = True
    task.lines.put('[run:worker-ready] {"event":"ready"}\n')
    task.lines.put("[run:device] active\n")
    task.lines.put("[run:provider] CPUExecutionProvider\n")
    task.finish(0)
    before = WorkerStatus(active=True)
    statuses = {worker.name: before, "cpu-1": WorkerStatus()}
    cpu = WorkerConfig("cpu-1", CPU)
    queue = PendingJobs([job], 1, False, "budget")
    assert scheduler_runtime.select_next_job(queue, cpu, statuses, 1, False) is None
    scheduler_runtime._monitor_process(task, worker, job, context["args"], io.StringIO(),
        lambda *_: None, statuses, context["scheduler_condition"], 0, "spawn", True, None)
    assert not before.cpu_fallback and statuses[worker.name].cpu_fallback
    assert scheduler_runtime.select_next_job(queue, cpu, statuses, 1, False) == 0
    assert not worker.device_active
