"""Functional checks of the worker protocol, synchronization and resource reuse."""
import io
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

from local_tts_renderer import cli_runtime as cli
from local_tts_renderer import scheduler_logging as log, scheduler_runtime as runtime
from local_tts_renderer.scheduler_failures import summarize_job_failure
from local_tts_renderer.worker_client import TaskProcess
from local_tts_renderer.worker_session import WorkerArguments, worker_timer
from test_scheduler_recovery import context  # noqa: F401


def test_persistent_monitor_consumes_one_queue_and_one_parse(context, monkeypatch):
    worker = context["worker"]
    job = context["pending_jobs"][0]
    task = TaskProcess(SimpleNamespace(process=SimpleNamespace(pid=1)), job)
    assert task.lines.maxsize > 0
    task.lines.put('{"heartbeat":true,"completed_chunks":1,"total_chunks":2}\n')
    task.lines.put('[2/2] 100.0% chapter=1/1 chunk=2 eta=0.0s\n')
    task.lines.put('{"event":"result","returncode":0}\n')
    task.finish(0)
    monkeypatch.setattr(runtime, "start_stdout_reader", lambda *_: pytest.fail("redundant reader"))
    matches, decodes = [], []
    match = runtime.PROGRESS_RE.match
    parse = log.json.loads
    regex = SimpleNamespace(match=lambda line: matches.append(line) or match(line))
    monkeypatch.setattr(log, "PROGRESS_RE", regex)
    monkeypatch.setattr(runtime, "PROGRESS_RE", regex)
    monkeypatch.setattr(log.json, "loads", lambda line: decodes.append(line) or parse(line))
    class Buffer(io.StringIO):
        flushes = 0

        def flush(self):
            self.flushes += 1
            super().flush()
    output = Buffer()
    result = runtime._monitor_process(task, worker, job, context["args"], output, lambda *_: None,
                                      context["statuses"], context["scheduler_condition"], 0, "render", True, None)
    assert result == (0, False, False)
    assert len(decodes) == 1
    assert sum(line.startswith("[2/") for line in matches) == 1
    assert context["statuses"][worker.name].progress_current == 2
    assert output.flushes == 1
    assert len(output.getvalue().splitlines()) == 3


def test_abandoned_output_queue_releases_blocked_producer():
    lines = log.OutputQueue()
    for _ in range(lines.maxsize):
        lines.put("output")
    done = threading.Event()
    def finish():
        lines.put(None)
        done.set()
    producer = threading.Thread(target=finish, daemon=True)
    producer.start()
    lines.abandoned.set()
    assert done.wait(3)
    producer.join()


def test_shared_runner_log_concurrent_producers(tmp_path):
    path = tmp_path / "subdir" / "run.jsonl"
    with log.RunnerLog(path) as writer:
        threads = [threading.Thread(target=log.append_runner_log, args=(writer, dict(i=i))) for i in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not writer.stream.closed
        assert sorted(json.loads(line)["i"] for line in path.read_text().splitlines()) == list(range(12))
    assert writer.stream.closed


def test_worker_arguments_reuse_and_layout_changes():
    template = WorkerArguments()
    seen = []
    def parse(argv):
        def full():
            seen.append(argv)
            return cli.argument_parser().parse_args(argv)
        return template.parse(argv, full)
    initial = ["--input", "book.md", "--chapter-index", "1", "--max-chars", "250", "--voice", "v"]
    next_job = ["--input", "other.md", "--chapter-index", "5", "--max-chars", "95", "--voice", "v"]
    first = parse(initial)
    second = parse(next_job)
    assert first.input == ["book.md"] and second.input == ["other.md"]
    assert second.chapter_index == 5 and second.max_chars == 95 and len(seen) == 1
    assert parse(next_job + ["--fresh"]).fresh
    assert not parse(initial).fresh
    assert parse(initial[:-1] + ["another"]).voice == "another"
    assert len(seen) == 4


def test_session_timer_reused_and_stopped(monkeypatch):
    messages = []
    ready = threading.Event()
    def receive(line, **kwargs):
        messages.append(json.loads(line))
        ready.set()
    monkeypatch.setattr(cli, "print", receive, raising=False)
    with worker_timer():
        first, thread = cli.start_progress_heartbeat({"chapter_index": 2}, .01)
        assert thread is None and ready.wait(3)
        first.set()
        ready.clear()
        second, _ = cli.start_progress_heartbeat({"chapter_index": 3}, .01)
        assert second is first and ready.wait(3)
        second.set()
    assert not first.thread.is_alive()
    assert {m["chapter_index"] for m in messages} == {2, 3}


def test_last_error_handles_split_utf8_and_trailing_blank_lines(tmp_path):
    path = tmp_path / "job.log"
    path.write_text("historical\n" * 5000 + "  " + "ą" * 3000 + "\n   \n" * 800, encoding="utf-8")
    assert summarize_job_failure(path) == "ą" * 240
    path.write_text("prefix\n" + "a" * 90 + " " * 12 + "b" * 4092)
    assert summarize_job_failure(path) == "a" * 90 + " " * 12 + "b" * 138
    path.write_text("\n   \n")
    assert summarize_job_failure(path) is None


def test_debug_is_lazy(monkeypatch):
    monkeypatch.delenv("LOCAL_TTS_DEBUG", raising=False)
    log.debug_log(False, lambda: pytest.fail("formatted disabled message"))


def test_spawn_recovery_and_failure_logs_outside_dispatch_lock(context, monkeypatch):
    from local_tts_renderer.scheduler_types import WorkerConfig, WorkerStatus
    condition = threading.Condition(threading.Lock())
    context.update(scheduler_condition=condition, worker=WorkerConfig("gpu-1", "CUDAExecutionProvider"),
                   statuses={"gpu-1": WorkerStatus()}, worker_temp_dirs={"gpu-1": context["worker_temp_dirs"]["cpu-1"]})
    observed = []
    def outside(name):
        assert condition.acquire(blocking=False), name
        condition.release()
        observed.append(name)
    def spawn(*a, **kw):
        outside("spawn")
        return SimpleNamespace(stdout=["CUDA_CALL: error\n"], returncode=1, poll=lambda: 1, wait=lambda timeout: 1)
    monkeypatch.setattr(runtime.subprocess, "Popen", spawn)
    monkeypatch.setattr(runtime, "clear_directory_contents", lambda _: outside("cleanup"))
    monkeypatch.setattr(runtime, "print_batch_summary", lambda *_: outside("summary"))
    monkeypatch.setattr(runtime, "print_final_job_failure", lambda *_: outside("failure"))
    runtime.run_worker(**context)
    assert context["counters"]["failed"] == 1
    assert observed.count("cleanup") == 2
    assert {"spawn", "summary", "failure"} <= set(observed)


def test_stop_during_spawn_reaps_new_child_and_keeps_job(context, monkeypatch):
    stop = context["args"]._scheduler_stop = threading.Event()
    closed = []
    stream = io.StringIO()
    def spawn(*args, **kwargs):
        stop.set()
        return SimpleNamespace(stdout=stream, poll=lambda: 0, wait=lambda timeout: closed.append(True))
    monkeypatch.setattr(runtime.subprocess, "Popen", spawn)
    runtime.run_worker(**context)
    assert stream.closed
    assert closed and len(context["pending_jobs"]) == 1
    assert context["counters"]["active"] == 0


def test_reuse_persistent_environment_and_prepared_paths(context, monkeypatch):
    worker = context["worker"]
    job = context["pending_jobs"][0]
    context["pending_jobs"].append(job)
    environments = []
    class Client:
        alive = False
        def __init__(self, _):
            self.process = SimpleNamespace(pid=1)
        def submit(self, command, job, **kwargs):
            environments.append(kwargs["env"])
            self.alive = True
            task = TaskProcess(self, job)
            task.finish(0)
            return task
        def close(self):
            pass
    monkeypatch.setattr("local_tts_renderer.worker_client.PersistentClient", Client)
    args = context["args"]
    args.worker_mode = "persistent"
    args._model_path = str(Path(args.model_dir).resolve())
    args._output_path = str(Path(args.output_dir).resolve())
    runtime.run_worker(**context)
    assert len(environments) == 2 and environments[0] is environments[1]
    assert environments[0]["ONNX_PROVIDER"] == worker.provider
