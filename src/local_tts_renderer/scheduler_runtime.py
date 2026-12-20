from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from .part_naming import checkpoint_path_for

from .document_helpers import slugify
from .scheduler_failures import print_final_job_failure
from .scheduler_progress import ProgressWatchdog
from .worker_client import persistent_lifecycle
from .execution_options import CPU, worker_environment
from .scheduler_queue import PendingJobs

from .scheduler_jobs import (
    build_worker_command,
    clear_directory_contents,
    cpu_idle_wait_seconds,
    re_slug,
    resolve_job_max_chars,
    select_next_job,
)
from .scheduler_logging import (
    PROGRESS_RE,
    append_runner_log,
    debug_log,
    is_debug_enabled,
    parse_heartbeat_line,
    print_batch_summary,
    print_worker_progress,
    resolve_worker_silence_timeout,
    start_stdout_reader,
    timestamp,
    is_bootstrap_phase,
    phase_from_text,
    OutputQueue,
)
from .scheduler_process import (
    is_scheduler_paused,
    register_process,
    terminate_process_tree,
    unregister_process,
)
from .scheduler_types import ChapterJob, WorkerConfig, WorkerStatus, WORKER_WAIT_LOG_INTERVAL_SECONDS


def _resolve_retry_route(
    job: ChapterJob,
    worker: WorkerConfig,
    statuses: dict[str, WorkerStatus],
    *,
    provider_failed: bool,
) -> tuple[str | None, bool]:
    if not provider_failed or worker.provider == "CPUExecutionProvider":
        return job.preferred_provider, False
    if any(name.startswith("cpu-") and not status.retired for name, status in statuses.items()):
        return "CPUExecutionProvider", True
    return worker.provider, False


@contextmanager
def _active_slot(worker, statuses, counters, condition):
    """Release a claimed job even if preparation, monitoring or logging fails."""
    try:
        yield
    finally:
        with condition:
            counters["active"] -= 1
            if statuses[worker.name].active:
                statuses[worker.name] = WorkerStatus(idle_since=time.time())
            if counters["active"] == 0:
                condition.notify_all()
            elif worker.provider != "CPUExecutionProvider" and not any(
                    key.startswith("gpu-") and s.active and not s.cpu_fallback for key, s in statuses.items()):
                # CPU eligibility changes when the last GPU stops.
                condition.notify_all()


def _stop_and_wait(process):
    """A retry must never race a previous process still writing its output."""
    if process.poll() is None:
        terminate_process_tree(process, force=False)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        terminate_process_tree(process, force=True)
        process.wait(timeout=5)


def _monitor_process(
    process, worker, job, args, handle, log_event, statuses, scheduler_condition,
    started_at, worker_phase, persistent_client, bootstrap, readers=None,
) -> tuple[int, bool, bool]:
    """Drain worker output until the task finishes or a watchdog fires."""
    assert process.stdout is not None
    output_queue = process.lines if persistent_client else OutputQueue()
    try:
        if persistent_client is None:
            reader = start_stdout_reader(process.stdout, output_queue)
            if readers is not None:
                readers.callback(reader.join, timeout=1.0)
        return _consume_output(output_queue, process, worker, job, args, handle, log_event, statuses,
                               scheduler_condition, started_at, worker_phase, persistent_client, bootstrap)
    finally:
        output_queue.abandoned.set()


def _consume_output(output_queue, process, worker, job, args, handle, log_event, statuses,
                    scheduler_condition, started_at, worker_phase, persistent_client, bootstrap):
    saw_cuda_error = timed_out = False
    last_flush = time.time()
    watchdog = ProgressWatchdog(getattr(args, "worker_progress_timeout_seconds", 0.0))
    last_output_at = time.time()
    last_wait_log_at = 0.0
    while True:
        try:
            line = output_queue.get(timeout=1.0)
        except queue.Empty:
            if process.poll() is not None and output_queue.empty():
                break
            line = ""
        if line is None:
            break
        if line:
            marker = line.strip().lower()
            if marker in ("[run:device] active", "[run:device] idle"):
                worker.device_active = marker == "[run:device] active"
            heartbeat_payload = parse_heartbeat_line(line)
            match = PROGRESS_RE.match(line.strip())
            watchdog.record(line, time.monotonic(), heartbeat_payload, match)
            last_output_at = time.time()
        now = time.time()
        idle_seconds = now - last_output_at
        effective_timeout = resolve_worker_silence_timeout(args, worker_phase)
        if not line and (now - last_wait_log_at) >= WORKER_WAIT_LOG_INTERVAL_SECONDS:
            print(
                f"[batch:wait] worker={worker.name} chapter={job.chapter_index} phase={worker_phase} "
                f"idle={idle_seconds:.1f}s timeout={effective_timeout:.1f}s",
                flush=True,
            )
            if is_debug_enabled(args.debug):
                debug_log(
                    True,
                    f"worker_waiting worker={worker.name} chapter={job.chapter_index} "
                    f"phase={worker_phase} seconds_since_output={idle_seconds:.1f}",
                )
            last_wait_log_at = now
        reason = "silence"
        stalled = watchdog.stalled_seconds(time.monotonic())
        if stalled is not None:
            idle_seconds, effective_timeout = stalled, watchdog.timeout
            reason = "no_progress"
        if now - last_flush >= 1.0:
            handle.flush()
            last_flush = now
        if idle_seconds >= effective_timeout:
            timed_out = True
            details = dict(reason=reason, phase=worker_phase, idle_seconds=round(idle_seconds, 1),
                           timeout_seconds=effective_timeout)
            log_event("timeout", **details)
            handle.write(json.dumps({"ts": timestamp(), "event": "timeout", **details}) + "\n")
            handle.flush()
            print(
                f"[batch:timeout] worker={worker.name} chapter={job.chapter_index} phase={worker_phase} "
                f"idle={idle_seconds:.1f}s limit={effective_timeout:.1f}s",
                flush=True,
            )
            output_queue.abandoned.set()
            _stop_and_wait(process)
            debug_log(
                args.debug,
                lambda: f"worker_timeout worker={worker.name} chapter={job.chapter_index} attempt={job.attempt}",
            )
            break
        if line == "":
            continue
        lowered = line.strip().lower()
        next_phase = phase_from_text(worker_phase, lowered)
        worker_phase = "chapter_load" if persistent_client and process.ready and is_bootstrap_phase(next_phase) else next_phase
        if lowered.startswith("[run:device]"):
            handle.write(line)
            continue
        if lowered == "[run:provider] cpuexecutionprovider":
            with scheduler_condition:
                worker.provider = CPU
                worker.device_active = False
                statuses[worker.name] = replace(statuses[worker.name], cpu_fallback=worker.name.startswith("gpu-"))
                scheduler_condition.notify_all()
            saw_cuda_error = False
        if (
            "gpu_provider_failed" in lowered
            or "cudnn_status_execution_failed" in lowered
            or ("bad allocation" in lowered and worker.device_active)
            or "cuda_call" in lowered
            or ("onnxruntimeerror" in lowered and "cuda" in lowered)
        ):
            saw_cuda_error = True
        handle.write(line)
        if saw_cuda_error or "error" in lowered or "traceback" in lowered:
            handle.flush()
        if is_debug_enabled(args.debug):
            debug_log(True, f"worker_stdout worker={worker.name} line={line.strip()}")
        if heartbeat_payload is not None:
            with scheduler_condition:
                statuses[worker.name] = WorkerStatus(
                    chapter_title=heartbeat_payload.get("chapter_title") or job.chapter_title,
                    progress_current=int(heartbeat_payload.get("completed_chunks", 0)),
                    progress_total=int(heartbeat_payload.get("total_chunks", 0)),
                    percent=statuses[worker.name].percent,
                    eta_seconds=statuses[worker.name].eta_seconds,
                    active=True, cpu_fallback=worker.provider == CPU and worker.name.startswith("gpu-"),
                    started_at=started_at,
                    idle_since=0.0,
                )
            continue
        if match:
            current, total, percent, eta = match.groups()
            with scheduler_condition:
                statuses[worker.name] = WorkerStatus(
                    chapter_title=job.chapter_title, progress_current=int(current), progress_total=int(total),
                    cpu_fallback=worker.provider == CPU and worker.name.startswith("gpu-"), percent=float(percent), eta_seconds=float(eta), active=True, started_at=started_at)
            print_worker_progress(worker.name, job.chapter_title, match)
    handle.flush()
    if not timed_out:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _stop_and_wait(process)
    return process.returncode, timed_out, saw_cuda_error


@persistent_lifecycle
def run_worker(
    worker: WorkerConfig,
    pending_jobs: list[ChapterJob] | PendingJobs,
    args: argparse.Namespace,
    runner_log: Path,
    python_exe: Path,
    script_path: Path,
    total_jobs: int,
    total_chunks: int,
    statuses: dict[str, WorkerStatus],
    counters: dict[str, int],
    scheduler_condition,
    batch_started_at: float,
    worker_temp_dirs: dict[str, Path],
    chapter_cache_map: dict[Path, Path],
    gpu_bootstrap_lock=None,
    persistent_client=None,
) -> None:
    stop_event = getattr(args, "_scheduler_stop", None)
    if not pending_jobs and not getattr(pending_jobs, "planning", False) and not counters["active"]:
        return
    output_dir = Path(args._output_path) if hasattr(args, "_output_path") else Path(args.output_dir).resolve()
    worker_tmp = worker_temp_dirs[worker.name]
    assigned = worker.provider
    env = None
    package_root = str(Path(__file__).resolve().parent.parent)

    def summary():
        return (dict(statuses), counters.get("total_jobs", total_jobs), counters["done"],
                counters["failed"], counters["completed_chunks"], counters.get("total_chunks", total_chunks),
                batch_started_at)

    while True:
        idle_start = time.monotonic()
        with scheduler_condition:
            while True:
                if persistent_client is None or not persistent_client.alive:
                    worker.provider = assigned
                if stop_event is not None and stop_event.is_set():
                    return
                planning = getattr(pending_jobs, "planning", False)
                if not pending_jobs and not counters["active"] and not planning:
                    return
                release = getattr(args, "gpu_idle_release_seconds", 0) if assigned != CPU else 0
                if release and persistent_client and persistent_client.alive:
                    remaining = release - (time.monotonic() - idle_start)
                    if remaining <= 0 and not pending_jobs:
                        scheduler_condition.release()
                        try:
                            persistent_client.close()
                        finally:
                            scheduler_condition.acquire()
                        continue
                else:
                    remaining = None
                if remaining is not None and remaining <= 0:
                    remaining = None
                if is_scheduler_paused():
                    scheduler_condition.wait(timeout=min(0.5, remaining or 0.5))
                    continue
                status = statuses[worker.name]
                now = time.time()
                if status.idle_since > now:
                    wait_seconds = status.idle_since - now
                    scheduler_condition.wait(timeout=max(wait_seconds, 0.01))
                    continue
                job_index = select_next_job(pending_jobs, worker, statuses, args.cpu_max_chars, args.gpu_short_first)
                if job_index is not None:
                    job = pending_jobs.pop(job_index)
                    statuses[worker.name] = WorkerStatus(active=True, cpu_fallback=worker.provider == CPU and worker.name.startswith("gpu-"), started_at=now)
                    counters["active"] += 1
                    break
                if not statuses[worker.name].active and statuses[worker.name].idle_since == 0.0:
                    statuses[worker.name].idle_since = time.time()
                if counters["active"] == 0 and not planning:
                    return
                timeout = remaining
                if worker.provider == "CPUExecutionProvider":
                    budget_wait = cpu_idle_wait_seconds(pending_jobs, statuses[worker.name].idle_since, args.cpu_max_chars)
                    timeout = min((t for t in (remaining, budget_wait) if t is not None), default=None)
                scheduler_condition.wait(timeout=timeout)

        with _active_slot(worker, statuses, counters, scheduler_condition):
            source_path = job.source_path
            job_slug = re_slug(f"{source_path.stem}-{job.chapter_index:03d}-{job.chapter_title}")
            if job.segment_count > 1:
                job_slug += f"-segment-{job.segment_index:04d}"
            source_output_dir = output_dir / slugify(source_path.stem)
            job_log = source_output_dir / f"{job_slug}.runner.log"

            def log_event(event, **details):
                try:
                    append_runner_log(runner_log, {
                        "ts": timestamp(), "event": event, "worker": worker.name,
                        "provider": worker.provider, "assigned_provider": assigned, "input": str(source_path),
                        "chapter_index": job.chapter_index, "chapter_title": job.chapter_title,
                        "attempt": job.attempt, "log": str(job_log), **details,
                    })
                except OSError as exc:
                    if event == "start":
                        raise
                    print(f"[batch:log-error] event={event} error={exc!r}", flush=True)

            process = None
            readers = ExitStack()
            cleanup_failed = False
            saw_cuda_error = timed_out = False
            started_at = time.time()
            return_code = -9
            try:
                debug_log(args.debug, lambda: f"worker_pick worker={worker.name} chapter={job.chapter_index} attempt={job.attempt}")
                worker_max_chars = resolve_job_max_chars(worker, job, args)
                cache_path = chapter_cache_map.get(source_path)
                command = build_worker_command(
                    python_exe=python_exe,
                    script_path=script_path,
                    args=args,
                    source_path=source_path,
                    job=job,
                    worker_max_chars=worker_max_chars,
                    cache_path=cache_path,
                    worker=worker,
                )
                worker.device_active = False
                if persistent_client is None or not persistent_client.alive:
                    with ExitStack() as admission:
                        if gpu_bootstrap_lock is not None and worker.provider != CPU and args.serialize_gpu_bootstrap:
                            gpu_bootstrap_lock.acquire()
                            admission.callback(gpu_bootstrap_lock.release)
                        if stop_event is not None and stop_event.is_set():
                            with scheduler_condition:
                                pending_jobs.append(job)
                            return
                        env = worker_environment(args, worker, worker_tmp, package_root)
                    clear_directory_contents(worker_tmp)
                    worker_tmp.mkdir(parents=True, exist_ok=True)
                debug_log(
                    args.debug,
                    lambda: f"worker_spawn worker={worker.name} provider={worker.provider} temp={worker_tmp} "
                    f"chapter={job.chapter_index} attempt={job.attempt}",
                )
                started_at = time.time()
                log_event(
                    "start", max_chars=worker_max_chars, output_subdir=job.output_subdir, output_name=job.output_name,
                    text_start=job.text_start, text_end=job.text_end,
                    segment_index=job.segment_index, segment_count=job.segment_count,
                )
                with scheduler_condition:
                    statuses[worker.name] = WorkerStatus(chapter_title=job.chapter_title, active=True, started_at=started_at, cpu_fallback=worker.provider == CPU and worker.name.startswith("gpu-"))
                    snapshot = summary()
                print_batch_summary(*snapshot)
                job_log.parent.mkdir(parents=True, exist_ok=True)
                worker_phase = "bootstrap_spawn" if persistent_client and not persistent_client.alive else "spawn"
                with job_log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"ts": timestamp(), "worker": worker.name, "provider": worker.provider, "attempt": job.attempt, "max_chars": worker_max_chars, "trim_mode": args.trim_mode, "command": command}, ensure_ascii=False) + "\n")
                    handle.flush()
                    with scheduler_condition:
                        if stop_event is not None and stop_event.is_set():
                            pending_jobs.append(job)
                            return
                    spawn = subprocess.Popen if persistent_client is None else lambda cmd, **kw: persistent_client.submit(cmd, job, **kw)
                    process = spawn(
                        command,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        env=env,
                        cwd=str(Path.cwd()),
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        bufsize=1,
                        start_new_session=(os.name != "nt"),
                    )
                    job.fresh_pending = False
                    if persistent_client is None:
                        register_process(worker.name, process)
                    # Stop may race a slow OS spawn. Recheck after registration.
                    if stop_event is not None and stop_event.is_set():
                        if persistent_client:
                            process.lines.abandoned.set()
                        _stop_and_wait(process)
                        with scheduler_condition:
                            pending_jobs.append(job)
                        return
                    return_code, timed_out, saw_cuda_error = _monitor_process(
                        process, worker, job, args, handle, log_event, statuses, scheduler_condition,
                        started_at, worker_phase, persistent_client, None, readers,
                    )
            except Exception as exc:
                log_event("worker_exception", error=repr(exc))
                print(f"[batch:worker-error] worker={worker.name} chapter={job.chapter_index} error={exc!r}", flush=True)
            finally:
                try:
                    if persistent_client is None:
                        if process is not None and process.poll() is None:
                            _stop_and_wait(process)
                        unregister_process(worker.name)
                        readers.close()
                        close = getattr(getattr(process, "stdout", None), "close", None)
                        if close:
                            close()
                    elif return_code not in (0, 75) or timed_out:
                        persistent_client.close()
                except (OSError, subprocess.TimeoutExpired) as exc:
                    # Keep the process registered and fail closed if it cannot be reaped.
                    log_event("worker_cleanup_failed", error=repr(exc))
                    cleanup_failed = True

            if cleanup_failed:
                with scheduler_condition:
                    counters["failed"] += 1
                    statuses[worker.name] = WorkerStatus(retired=True)
                return

            debug_log(args.debug, lambda: f"worker_finish worker={worker.name} chapter={job.chapter_index} return_code={return_code}")
            log_event("finish", returncode=return_code, elapsed_seconds=round(time.time() - started_at, 1))
            failed = False
            retry_job = None
            partial = return_code == 75 and args.max_parts_per_run > 0
            may_retry = return_code != 0 and not partial and job.attempt <= args.max_retries and not job.fallback_locked
            pinned = may_retry and checkpoint_path_for(output_dir / job.output_subdir / job.output_name).exists()
            device_timeout = timed_out and worker.device_active
            recovery = return_code not in (0, 75) and (saw_cuda_error or device_timeout) and worker.provider != "CPUExecutionProvider"
            recovery_seconds = max(args.gpu_recovery_seconds, 20.0 if args.aggressive_gpu_recovery else 1.0) if recovery else 0
            with scheduler_condition:
                if return_code == 0:
                    counters["done"] += 1
                    counters["completed_chunks"] += job.estimated_chunks
                elif stop_event is not None and stop_event.is_set():
                    pending_jobs.append(job)
                elif partial:
                    pending_jobs.append(job)
                    scheduler_condition.notify_all()
                elif may_retry:
                    provider, locked = _resolve_retry_route(
                        job, worker, statuses, provider_failed=(saw_cuda_error or device_timeout) and getattr(args, "gpu_fallback_policy", "") != "strict")
                    if getattr(args, "gpu_fallback_policy", "") == "strict" and assigned != CPU:
                        provider = assigned
                    retry_job = replace(job, attempt=job.attempt + 1,
                                        render_max_chars=job.render_max_chars if pinned else None,
                                        require_gpu=assigned != CPU and getattr(args, "gpu_fallback_policy", "") == "strict",
                                        preferred_provider=provider, fallback_locked=locked)
                    pending_jobs.append(retry_job)
                    scheduler_condition.notify_all()
                else:
                    counters["failed"] += 1
                    failed = True
                statuses[worker.name] = WorkerStatus(idle_since=time.time() + recovery_seconds)
                snapshot = summary()
            if failed:
                print_final_job_failure(worker, job, job_log)
            elif retry_job:
                log_event("retry", next_attempt=retry_job.attempt, next_provider=retry_job.preferred_provider,
                          timeout_triggered=timed_out, cuda_error_detected=saw_cuda_error,
                          fallback_locked=retry_job.fallback_locked)
            elif partial:
                log_event("partial_continue")
            if recovery:
                clear_directory_contents(worker_tmp)
                print(f"[batch:recovery] worker={worker.name} provider={worker.provider} "
                      f"cooldown={recovery_seconds:.1f}s reason={'timeout' if timed_out else 'cuda_error'}", flush=True)
            print_batch_summary(*snapshot)
