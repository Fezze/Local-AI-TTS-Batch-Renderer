"""Verify launcher and instrumentation behavior without model inference or hardware sampling."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from local_tts_renderer import cli_runtime, model_bootstrap as bootstrap, providers
from scripts import doctor, benchmark_workers as benchmark
from test_model_bootstrap import fake_artifacts  # noqa: F401
from test_review_wrappers import project  # noqa: F401


@pytest.mark.parametrize("failed", ["bootstrap_models.py", "doctor.py", "run_tts_batch.py"])
def test_one_launcher_stops_on_first_failed_stage(project, failed):
    stages = ["bootstrap_models.py", "doctor.py", "run_tts_batch.py"]
    result = subprocess.run([sys.executable, "scripts/launch.py", "batch", "check", "--input", "file with spaces.md"],
                            cwd=project, env={**os.environ, "FAIL_SCRIPT": failed, "STUB_EXIT": "7"})
    assert result.returncode == 7
    calls = [json.loads(line) for line in (project / "calls.jsonl").read_text().splitlines()]
    assert [entry[0] for entry in calls] == stages[:stages.index(failed) + 1]
    assert len({entry[-1] for entry in calls}) == 1


def test_skip_doctor_preserves_bootstrap_and_arguments(project):
    subprocess.run([sys.executable, "scripts/launch.py", "single", "skip", "--input", "a.md"],
                   check=True, cwd=project)
    calls = [json.loads(line) for line in (project / "calls.jsonl").read_text().splitlines()]
    assert [entry[0] for entry in calls] == ["bootstrap_models.py", "md_to_audio.py"]
    assert all(entry[1] == ["--input", "a.md"] for entry in calls)


def test_validated_files_reuse_digest_without_taking_repair_lock(tmp_path, fake_artifacts, monkeypatch):
    artifacts, payloads = fake_artifacts
    for name, content in payloads.items():
        (tmp_path / name).write_bytes(content)
    original = bootstrap._file_sha256
    paths = []
    monkeypatch.setattr(bootstrap, "_file_sha256", lambda p: paths.append(p) or original(p))
    monkeypatch.setattr(bootstrap, "_try_lock", lambda *_: pytest.fail("valid files require no repair"))
    monkeypatch.setattr(doctor, "MODEL_ARTIFACTS", artifacts)
    bootstrap.ensure_model_files(tmp_path)
    assert doctor.check_models(tmp_path)[0]
    inherited = bootstrap.verified_assets(tmp_path)
    assert len(paths) == len(payloads)
    monkeypatch.setattr(bootstrap.os, "getppid", os.getpid)
    monkeypatch.setenv("_LOCAL_TTS_VERIFIED_ASSETS", inherited)
    bootstrap._verified_digest.cache_clear()
    cli_runtime.ensure_model_files(tmp_path)
    assert len(paths) == len(payloads)
    assert doctor.check_models(tmp_path)[0]
    assert len(paths) == 2 * len(payloads)
    changed = tmp_path / artifacts[0].filename
    new = tmp_path / "replacement"
    new.write_bytes(b"X" * changed.stat().st_size)
    new.replace(changed)
    with pytest.raises(bootstrap.ModelFileValidationError, match="checksum"):
        bootstrap.validate_model_file(changed, artifacts[0], verify_checksum=True)
    assert paths[-1] == changed


def test_unrelated_parent_does_not_reuse_validation(tmp_path, fake_artifacts, monkeypatch):
    _, payloads = fake_artifacts
    for name, content in payloads.items():
        (tmp_path / name).write_bytes(content)
    monkeypatch.setenv("_LOCAL_TTS_VERIFIED_ASSETS", bootstrap.verified_assets(tmp_path))
    bootstrap._verified_digest.cache_clear()
    monkeypatch.setattr(bootstrap, "_file_sha256", lambda p: "invalid")
    assert os.getpid() != os.getppid()
    assert not bootstrap._parent_verified(tmp_path / bootstrap.MODEL_ARTIFACTS[0].filename,
                                          bootstrap.MODEL_ARTIFACTS[0], os.environ["_LOCAL_TTS_VERIFIED_ASSETS"])
    with pytest.raises(bootstrap.ModelFileValidationError):
        bootstrap.validate_model_file(tmp_path / bootstrap.MODEL_ARTIFACTS[0].filename,
                                      bootstrap.MODEL_ARTIFACTS[0], verify_checksum=True)


def test_preflight_compiles_only_changed_source(tmp_path, monkeypatch):
    src = tmp_path / "src/local_tts_renderer"
    src.mkdir(parents=True)
    module = src / "example.py"
    module.write_text("x = 1\n")
    calls = []
    compile_file = doctor.py_compile.compile
    monkeypatch.setattr(doctor.py_compile, "compile", lambda path, **kw: calls.append(path) or compile_file(path, **kw))
    assert doctor.check_py_compile(tmp_path)[0]
    assert doctor.check_py_compile(tmp_path)[0]
    assert calls == [str(module)]
    module.write_text("x = 2\n")
    assert doctor.check_py_compile(tmp_path)[0]
    assert calls == [str(module)] * 2
    module.write_text("x =\n")
    assert not doctor.check_py_compile(tmp_path)[0]


def test_provider_probe_shared_across_doctor_and_scheduler(monkeypatch):
    calls = []
    runtime = SimpleNamespace(get_available_providers=lambda: calls.append(1) or ["CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    ok, messages = doctor.check_onnx(None)
    assert ok and "not tested" in messages[0]
    providers.probe_available_providers().clear()
    assert providers.probe_available_providers() == ["CPUExecutionProvider"]
    assert calls == [1]


def test_gpu_reader_reuses_handles_and_filters_processes(monkeypatch):
    calls = []
    fake = SimpleNamespace(
        nvmlInit=lambda: calls.append("init"),
        nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetCount=lambda: 2,
        nvmlDeviceGetHandleByIndex=lambda i: calls.append(i) or i,
        nvmlDeviceGetComputeRunningProcesses=lambda i: [
            SimpleNamespace(pid=100, usedGpuMemory=10+i),
            SimpleNamespace(pid=200, usedGpuMemory=None),
            SimpleNamespace(pid=300, usedGpuMemory=500)])
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    with benchmark.gpu_memory_reader() as read:
        assert read({100, 200}) == 21
        assert read({300}) == 1000
    assert calls == ["init", 0, 1, "shutdown"]


def test_worker_end_is_recorded_before_next_sampler_poll(monkeypatch):
    monkeypatch.setattr(benchmark, "run_worker", lambda: None)
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(monotonic=lambda: 123.0))
    result = benchmark.Completion(2)
    result.run()
    assert not result.finished.is_set()
    result.run()
    assert result.finished.is_set() and result.ended_at == 123.0
