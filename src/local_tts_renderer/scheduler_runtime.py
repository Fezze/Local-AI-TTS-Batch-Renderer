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
    update_worker_phase,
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
    if any(name.startswith("cpu-") for name in statuses):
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
    started_at, worker_phase, persistent_client, bootstrap,
) -> tuple[int, bool, bool]:
    """Drain worker output until the task finishes or a watchdog fires."""
    saw_cuda_error = timed_out = False
    assert process.stdout is not None
    output_queue: queue.Queue[str | None] = queue.Queue()
    reader_thread = start_stdout_reader(process.stdout, output_queue)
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
            watchdog.observe(line, time.monotonic())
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
            _stop_and_wait(process)
            debug_log(
                args.debug,
                f"worker_timeout worker={worker.name} chapter={job.chapter_index} attempt={job.attempt}",
            )
            break
        if line == "":
            continue
        next_phase = update_worker_phase(worker_phase, line)
        worker_phase = "chapter_load" if persistent_client and process.ready and is_bootstrap_phase(next_phase) else next_phase
        if bootstrap is not None and (process.ready if persistent_client else worker_phase in {"chapter_load", "render"}):
            bootstrap.close()
            bootstrap = None
            print(f"[batch:bootstrap-lock] worker={worker.name} released phase={worker_phase}", flush=True)
        lowered = line.lower()
        if (
            "cudnn_status_execution_failed" in lowered
            or "bad allocation" in lowered
            or "cuda_call" in lowered
            or ("onnxruntimeerror" in lowered and "cuda" in lowered)
        ):
            saw_cuda_error = True
        handle.write(line)
        handle.flush()
        if is_debug_enabled(args.debug):
            debug_log(True, f"worker_stdout worker={worker.name} line={line.strip()}")
        heartbeat_payload = parse_heartbeat_line(line)
        if heartbeat_payload is not None:
            with scheduler_condition:
                statuses[worker.name] = WorkerStatus(
                    chapter_title=heartbeat_payload.get("chapter_title") or job.chapter_title,
                    progress_current=int(heartbeat_payload.get("completed_chunks", 0)),
                    progress_total=int(heartbeat_payload.get("total_chunks", 0)),
                    percent=statuses[worker.name].percent,
                    eta_seconds=statuses[worker.name].eta_seconds,
                    active=True,
                    started_at=started_at,
                    idle_since=0.0,
                )
            continue
        if PROGRESS_RE.match(line.strip()):
            with scheduler_condition:
                match = PROGRESS_RE.match(line.strip())
                if match:
                    current, total, percent, eta = match.groups()
                    statuses[worker.name] = WorkerStatus(
                        chapter_title=job.chapter_title,
                        progress_current=int(current),
                        progress_total=int(total),
                        percent=float(percent),
                        eta_seconds=float(eta),
                        active=True,
                        started_at=started_at,
                        idle_since=0.0,
                    )
                    print_worker_progress(worker.name, job.chapter_title, line)
    reader_thread.join(timeout=1.0)
    if not timed_out:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _stop_and_wait(process)
    return process.returncode, timed_out, saw_cuda_error


@persistent_lifecycle
def run_worker(
    worker: WorkerConfig,
    pending_jobs: list[ChapterJob],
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
    gpu_bootstrap_lock,
    persistent_client=None,
) -> None:
    stop_event = getattr(args, "_scheduler_stop", None)
    while True:
        with scheduler_condition:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return
                if is_scheduler_paused():
                    scheduler_condition.wait(timeout=0.5)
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
                    counters["active"] += 1
                    break
                if not statuses[worker.name].active and statuses[worker.name].idle_since == 0.0:
                    statuses[worker.name].idle_since = time.time()
                if counters["active"] == 0:
                    debug_log(args.debug, f"worker_exit worker={worker.name} reason=no_active_jobs")
                    return
                timeout = None
                if worker.provider == "CPUExecutionProvider":
                    timeout = cpu_idle_wait_seconds(pending_jobs, statuses[worker.name].idle_since, args.cpu_max_chars)
                scheduler_condition.wait(timeout=timeout)

        with _active_slot(worker, statuses, counters, scheduler_condition):
            source_path = job.source_path
            job_slug = re_slug(f"{source_path.stem}-{job.chapter_index:03d}-{job.chapter_title}")
            if job.segment_count > 1:
                job_slug += f"-segment-{job.segment_index:04d}"
            output_dir = Path(args.output_dir).resolve()
            source_output_dir = output_dir / slugify(source_path.stem)
            job_log = source_output_dir / f"{job_slug}.runner.log"

            def log_event(event, **details):
                try:
                    append_runner_log(runner_log, {
                        "ts": timestamp(), "event": event, "worker": worker.name,
                        "provider": worker.provider, "input": str(source_path),
                        "chapter_index": job.chapter_index, "chapter_title": job.chapter_title,
                        "attempt": job.attempt, "log": str(job_log), **details,
                    })
                except OSError as exc:
                    if event == "start":
                        raise
                    print(f"[batch:log-error] event={event} error={exc!r}", flush=True)

            process = None
            bootstrap = ExitStack()
            cleanup_failed = False
            saw_cuda_error = timed_out = False
            started_at = time.time()
            return_code = -9
            try:
                debug_log(args.debug, f"worker_pick worker={worker.name} chapter={job.chapter_index} attempt={job.attempt}")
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
                )

                env = os.environ.copy()
                package_root = str(Path(__file__).resolve().parent.parent)
                env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
                env["ONNX_PROVIDER"] = worker.provider
                env["PYTHONUTF8"] = "1"
                env["PYTHONUNBUFFERED"] = "1"
                if getattr(args, "worker_progress_timeout_seconds", 0) > 0:
                    env["LOCAL_TTS_REPORT_EACH_CHUNK"] = "1"
                worker_tmp = worker_temp_dirs[worker.name]
                if persistent_client is None or not persistent_client.alive:
                    clear_directory_contents(worker_tmp)
                worker_tmp.mkdir(parents=True, exist_ok=True)
                env["TMPDIR"] = str(worker_tmp)
                env["TEMP"] = str(worker_tmp)
                env["TMP"] = str(worker_tmp)
                env["LOCAL_TTS_TEMP_DIR"] = str(worker_tmp)
                if args.debug:
                    env["LOCAL_TTS_DEBUG"] = "1"
                should_serialize_bootstrap = args.serialize_gpu_bootstrap and worker.provider != "CPUExecutionProvider"
                serialize = should_serialize_bootstrap and (persistent_client is None or not persistent_client.alive)
                if serialize:
                    print(f"[batch:bootstrap-lock] worker={worker.name} waiting", flush=True)
                    gpu_bootstrap_lock.acquire()
                    bootstrap.callback(gpu_bootstrap_lock.release)
                    print(f"[batch:bootstrap-lock] worker={worker.name} acquired", flush=True)
                debug_log(
                    args.debug,
                    f"worker_spawn worker={worker.name} provider={worker.provider} temp={worker_tmp} "
                    f"chapter={job.chapter_index} attempt={job.attempt}",
                )
                started_at = time.time()
                log_event(
                    "start", output_subdir=job.output_subdir, output_name=job.output_name,
                    text_start=job.text_start, text_end=job.text_end,
                    segment_index=job.segment_index, segment_count=job.segment_count,
                )
                with scheduler_condition:
                    statuses[worker.name] = WorkerStatus(chapter_title=job.chapter_title, active=True, started_at=started_at, idle_since=0.0)
                    print_batch_summary(statuses, total_jobs, counters["done"], counters["failed"], counters["completed_chunks"], total_chunks, batch_started_at)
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
                    return_code, timed_out, saw_cuda_error = _monitor_process(
                        process, worker, job, args, handle, log_event, statuses, scheduler_condition,
                        started_at, worker_phase, persistent_client, bootstrap if serialize else None,
                    )
            except Exception as exc:
                log_event("worker_exception", error=repr(exc))
                print(f"[batch:worker-error] worker={worker.name} chapter={job.chapter_index} error={exc!r}", flush=True)
            finally:
                bootstrap.close()
                try:
                    if persistent_client is None:
                        if process is not None and process.poll() is None:
                            _stop_and_wait(process)
                        unregister_process(worker.name)
                    elif return_code not in (0, 75) or timed_out or saw_cuda_error:
                        persistent_client.close()
                except (OSError, subprocess.TimeoutExpired) as exc:
                    # Keep the process registered and fail closed if it cannot be reaped.
                    log_event("worker_cleanup_failed", error=repr(exc))
                    cleanup_failed = True

            if cleanup_failed:
                with scheduler_condition:
                    counters["failed"] += 1
                return

            debug_log(args.debug, f"worker_finish worker={worker.name} chapter={job.chapter_index} return_code={return_code}")
            log_event("finish", returncode=return_code, elapsed_seconds=round(time.time() - started_at, 1))
            with scheduler_condition:
                if return_code == 0:
                    counters["done"] += 1
                    counters["completed_chunks"] += job.estimated_chunks
                elif stop_event is not None and stop_event.is_set():
                    pending_jobs.append(job)
                elif return_code == 75 and args.max_parts_per_run > 0:
                    pending_jobs.append(job)
                    log_event("partial_continue")
                    debug_log(
                        args.debug,
                        f"worker_partial_continue chapter={job.chapter_index} attempt={job.attempt}",
                    )
                else:
                    if job.attempt <= args.max_retries:
                        if job.fallback_locked:
                            counters["failed"] += 1
                            debug_log(args.debug, f"worker_failed_final chapter={job.chapter_index} reason=fallback_locked")
                            print_final_job_failure(worker, job, job_log)
                            statuses[worker.name] = WorkerStatus(idle_since=time.time())
                            print_batch_summary(statuses, total_jobs, counters["done"], counters["failed"], counters["completed_chunks"], total_chunks, batch_started_at)
                            continue
                        retry_provider, fallback_locked = _resolve_retry_route(
                            job,
                            worker,
                            statuses,
                            provider_failed=saw_cuda_error or timed_out,
                        )
                        retry_job = replace(
                            job,
                            attempt=job.attempt + 1,
                            render_max_chars=(job.render_max_chars if checkpoint_path_for(
                                output_dir / job.output_subdir / job.output_name).exists() else None),
                            preferred_provider=retry_provider,
                            fallback_locked=fallback_locked,
                        )
                        pending_jobs.append(retry_job)
                        log_event("retry", next_attempt=retry_job.attempt, next_provider=retry_provider,
                                  timeout_triggered=timed_out, cuda_error_detected=saw_cuda_error,
                                  fallback_locked=fallback_locked)
                        debug_log(
                            args.debug,
                            f"worker_retry_enqueued chapter={job.chapter_index} next_attempt={retry_job.attempt} "
                            f"next_provider={retry_provider}",
                        )
                    else:
                        counters["failed"] += 1
                        debug_log(args.debug, f"worker_failed_final chapter={job.chapter_index} attempts={job.attempt}")
                        print_final_job_failure(worker, job, job_log)
                if (saw_cuda_error or timed_out) and worker.provider != "CPUExecutionProvider":
                    recovery_seconds = max(args.gpu_recovery_seconds, 1.0)
                    if args.aggressive_gpu_recovery:
                        recovery_seconds = max(recovery_seconds, 20.0)
                    statuses[worker.name] = WorkerStatus(idle_since=time.time() + recovery_seconds)
                    clear_directory_contents(worker_temp_dirs[worker.name])
                    print(
                        f"[batch:recovery] worker={worker.name} provider={worker.provider} cooldown={recovery_seconds:.1f}s reason={'timeout' if timed_out else 'cuda_error'}",
                        flush=True,
                    )
                else:
                    statuses[worker.name] = WorkerStatus(idle_since=time.time())
                print_batch_summary(statuses, total_jobs, counters["done"], counters["failed"], counters["completed_chunks"], total_chunks, batch_started_at)
