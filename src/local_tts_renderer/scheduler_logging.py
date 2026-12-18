from __future__ import annotations

import argparse
import json
import os
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from .scheduler_types import WORKER_PROGRESS_INTERVAL_SECONDS, WorkerStatus


_LAST_BATCH_SUMMARY: tuple[int, int, int, int, int] | None = None
_LAST_WORKER_PROGRESS: dict[str, tuple[float, int, int]] = {}
PROGRESS_RE = re.compile(r"^\[(\d+)/(\d+)\]\s+([0-9.]+)% .* eta=([0-9.]+)s")


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def is_debug_enabled(flag: bool = False) -> bool:
    env_enabled = os.environ.get("LOCAL_TTS_DEBUG", "").strip().lower() in {"1", "true", "yes", "on", "debug"}
    return flag or env_enabled


def debug_log(enabled: bool, message) -> None:
    if not is_debug_enabled(enabled):
        return
    if callable(message):
        message = message()
    print(f"[batch:debug {timestamp()}] {message}", flush=True)


class RunnerLog:
    """One synchronized JSONL stream per batch. Preserve immediate event visibility."""
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a", encoding="utf-8", buffering=1)
        return self

    def __exit__(self, *_):
        self.stream.close()


def append_runner_log(log_path: Path | RunnerLog, payload: dict) -> None:
    if isinstance(log_path, RunnerLog):
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with log_path.lock:
            log_path.stream.write(line)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


class OutputQueue(queue.Queue):
    """Bound buffered lines. Drain pipes if a monitor has exited on error or timeout."""
    def __init__(self):
        super().__init__(maxsize=256)
        self.abandoned = threading.Event()

    def put(self, item, block=True, timeout=None):
        if not block or timeout is not None:
            return super().put(item, block, timeout)
        while not self.abandoned.is_set():
            try:
                return super().put(item, timeout=0.1)
            except queue.Full:
                pass


def start_stdout_reader(stream, output_queue: "queue.Queue[str | None]") -> threading.Thread:
    def read_stream() -> None:
        try:
            for line in stream:
                output_queue.put(line)
        finally:
            output_queue.put(None)

    thread = threading.Thread(target=read_stream, name="tts-runner-stdout", daemon=True)
    thread.start()
    return thread


def parse_heartbeat_line(line: str) -> dict | None:
    stripped = line.strip()
    if not stripped.startswith("{") or '"heartbeat"' not in stripped:
        return None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return payload if payload.get("heartbeat") is True else None


def parse_worker_done_line(line: str) -> dict | None:
    stripped = line.strip()
    if not stripped.startswith("{"):
        return None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return payload if payload.get("worker_job_done") is True else None


def update_worker_phase(current_phase: str, line: str) -> str:
    return phase_from_text(current_phase, line.strip().lower())


def phase_from_text(current_phase: str, text: str) -> str:
    if "[run:bootstrap] loading onnxruntime..." in text:
        return "bootstrap_onnxruntime"
    if "[run:bootstrap] loading kokoro_onnx..." in text:
        return "bootstrap_model_load"
    if "[run:bootstrap] creating kokoro session..." in text:
        return "bootstrap_session"
    if "[run:warmup] start" in text:
        return "warmup"
    if "[run:warmup] done" in text or text.startswith("[run:worker-ready]"):
        return "chapter_load"
    if text.startswith("[run:render] start"):
        return "render"
    if text.startswith("[") and "/" in text and "chapter=" in text and "chunk=" in text:
        return "render"
    return current_phase


def is_bootstrap_phase(phase: str) -> bool:
    return phase.startswith("bootstrap") or phase == "warmup"


def resolve_worker_silence_timeout(args: argparse.Namespace, phase: str) -> float:
    worker_timeout = max(float(args.worker_silence_timeout_seconds), 1.0)
    if not is_bootstrap_phase(phase):
        return worker_timeout
    bootstrap_timeout = max(float(args.bootstrap_silence_timeout_seconds), 1.0)
    return min(worker_timeout, bootstrap_timeout)


def format_seconds(seconds: float) -> str:
    total = max(int(seconds), 0)
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{secs:02d}s"


def print_batch_summary(
    statuses: dict[str, WorkerStatus],
    total_jobs: int,
    done_jobs: int,
    failed_jobs: int,
    completed_chunks: int,
    total_chunks: int,
    started_at: float,
) -> None:
    global _LAST_BATCH_SUMMARY
    running_jobs = sum(1 for status in statuses.values() if status.active)
    active_chunks = sum(status.progress_current for status in statuses.values() if status.active)
    done_chunk_equivalent = min(completed_chunks + active_chunks, total_chunks) if total_chunks else 0
    done_percent = (done_chunk_equivalent / total_chunks * 100.0) if total_chunks else 100.0
    elapsed_seconds = max(time.time() - started_at, 0.0)
    avg_chunk_seconds = (elapsed_seconds / done_chunk_equivalent) if done_chunk_equivalent else 0.0
    remaining_chunks = max(total_chunks - done_chunk_equivalent, 0)
    batch_eta_seconds = avg_chunk_seconds * remaining_chunks
    state = (done_jobs, running_jobs, failed_jobs, int(batch_eta_seconds), int(done_percent))
    if _LAST_BATCH_SUMMARY == state:
        return
    _LAST_BATCH_SUMMARY = state
    suffix = f" | eta {format_seconds(batch_eta_seconds)}" if running_jobs else ""
    print(f"[batch] done {done_jobs}/{total_jobs} | {done_percent:.1f}% | running {running_jobs} | failed {failed_jobs}{suffix}", flush=True)


def print_worker_progress(worker_name: str, chapter_title: str, line: str) -> None:
    match = PROGRESS_RE.match(line.strip()) if isinstance(line, str) else line
    if not match:
        return
    current, total, percent, eta = match.groups()
    current_int = int(current)
    total_int = int(total)
    now = time.time()
    last = _LAST_WORKER_PROGRESS.get(worker_name)
    if last is not None:
        last_ts, last_current, last_total = last
        if total_int == last_total and current_int < total_int and (now - last_ts) < WORKER_PROGRESS_INTERVAL_SECONDS:
            return
        if total_int == last_total and current_int == last_current:
            return
    _LAST_WORKER_PROGRESS[worker_name] = (now, current_int, total_int)
    print(
        f"[{worker_name}] {chapter_title} | chunk {current}/{total} | {float(percent):.1f}% | eta {format_seconds(float(eta))}",
        flush=True,
    )
