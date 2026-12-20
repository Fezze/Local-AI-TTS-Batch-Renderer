from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path

from .render_guard import validate_settings
from .scheduler_pipeline import source_plans
from .scheduler_queue import PendingJobs
from .scheduler_args import expand_inputs, parse_args
from .input_paths import validate_source_outputs
from .providers import build_worker_provider_list, parse_provider_priority, probe_available_providers
from .scheduler_jobs import (
    build_jobs,
    prepare_worker_temp_dirs,
)
from .scheduler_logging import RunnerLog, append_runner_log, debug_log, timestamp
from .scheduler_process import (
    start_console_controls,
    terminate_all_active_processes,
    wait_for_active_processes,
)
from .scheduler_runtime import run_worker
from .scheduler_setup import log_scheduler_runtime, prepare_scheduler_runtime
from .scheduler_types import WorkerStatus


def main() -> int:
    args = parse_args()
    if args.debug:
        os.environ["LOCAL_TTS_DEBUG"] = "1"
    inputs = expand_inputs(args.input)
    print(f"[batch:init] inputs_resolved={len(inputs)} output_dir={Path(args.output_dir).resolve()}", flush=True)
    if not inputs:
        print("No input files found.")
        return 2
    try:
        validate_source_outputs(inputs)
        validate_settings(**dict(vars(args), max_phoneme_chars=getattr(args, "max_phoneme_chars", 0)))
    except ValueError as exc:
        print(str(exc))
        return 2
    output_dir = Path(args.output_dir).resolve()
    print(
        "[batch:config] "
        f"gpu_workers={args.gpu_workers} cpu_workers={args.cpu_workers} "
        f"worker_mode={getattr(args, 'worker_mode', 'subprocess')} "
        f"max_retries={args.max_retries} silence_timeout={args.worker_silence_timeout_seconds}s "
        f"bootstrap_timeout={args.bootstrap_silence_timeout_seconds}s "
        f"trim_mode={args.trim_mode} mp3_only={args.mp3_only} warmup={'on' if bool(args.warmup_text.strip()) else 'off'} "
        f"max_parts_per_run={args.max_parts_per_run} "
        f"job_max_chars={getattr(args, 'job_max_chars', None) if getattr(args, 'job_max_chars', None) is not None else 'auto'} "
        f"target_minutes={args.max_part_minutes} "
        f"gpu_recovery={args.gpu_recovery_seconds}s aggressive_recovery={args.aggressive_gpu_recovery} "
        f"serialize_gpu_bootstrap={args.serialize_gpu_bootstrap} "
        f"console_controls={'off' if args.no_console_controls else 'on'}",
        flush=True,
    )

    def plan(source):
        return build_jobs(
            [source],
            output_dir,
            args.fresh,
            force=args.force,
            debug=args.debug,
            md_single_chapter=getattr(args, "md_single_chapter", False),
            max_chapter_chars=getattr(args, "max_chapter_chars", 0),
            md_chapter_heading_level=getattr(args, "md_chapter_heading_level", 0),
            job_max_chars=getattr(args, "job_max_chars", None),
            max_part_minutes=args.max_part_minutes, speed=args.speed, silence_ms=args.silence_ms,
            max_chars=args.max_chars,
            render_settings=dict(voice=args.voice, trim_mode=args.trim_mode, mp3_only=args.mp3_only,
                                 keep_chunks=args.keep_chunks, max_phoneme_chars=getattr(args, "max_phoneme_chars", 0)),
            max_phoneme_chars=getattr(args, "max_phoneme_chars", 0),
        )

    plans = source_plans(inputs, plan)
    chapter_jobs, skipped_jobs, chapter_cache_map = [], [], {}
    try:
        for queued, completed, caches in plans:
            chapter_jobs.extend(queued)
            skipped_jobs.extend(completed)
            chapter_cache_map.update(caches)
            if queued:
                break
    except (ValueError, OSError) as exc:
        print(str(exc))
        return 2
    if not chapter_jobs:
        if skipped_jobs:
            print(f"Nothing to do. Skipped {len(skipped_jobs)} completed chapter jobs.")
            return 0
        print("No chapter jobs found.")
        return 2
    print(f"[batch:plan] chapter_jobs={len(chapter_jobs)} skipped_completed={len(skipped_jobs)}", flush=True)

    try:
        runtime = prepare_scheduler_runtime(args, inputs, output_dir)
    except ValueError as exc:
        plans.close()
        print(str(exc))
        return 2
    try:
        with RunnerLog(runtime.runner_log) as runner_log:
            return _execute(args, inputs, runtime, runner_log, plans, chapter_jobs, skipped_jobs, chapter_cache_map)
    finally:
        plans.close()
        shutil.rmtree(runtime.run_tmp_root, ignore_errors=True)


def _execute(args, inputs, runtime, runner_log, plans, chapter_jobs, skipped_jobs, chapter_cache_map):
    workers = runtime.workers
    worker_temp_dirs = runtime.worker_temp_dirs
    log_scheduler_runtime(args, runtime)

    append_runner_log(
        runner_log,
        {
            "ts": timestamp(),
            "event": "batch_start",
            "planning": len(inputs) > 1,
            "inputs": [str(path) for path in inputs],
            "chapter_jobs": len(chapter_jobs),
            "skipped_completed_jobs": len(skipped_jobs),
            "workers": [worker.__dict__ for worker in workers],
            "worker_mode": getattr(args, "worker_mode", "subprocess"),
        },
    )
    if skipped_jobs:
        print(f"[batch] skipped completed {len(skipped_jobs)}", flush=True)
    print(f"[batch] queued {len(chapter_jobs)} | skipped {len(skipped_jobs)}", flush=True)

    total_chunks = sum(job.estimated_chunks for job in chapter_jobs)
    now = time.time()
    statuses = {worker.name: WorkerStatus(idle_since=now) for worker in workers}
    counters = {"done": 0, "failed": 0, "active": 0, "completed_chunks": 0}
    scheduler_lock = threading.Lock()
    scheduler_condition = threading.Condition(scheduler_lock)
    controls_stop, controls_thread = start_console_controls(
        scheduler_condition=scheduler_condition,
        workers=workers,
        enabled=not args.no_console_controls,
    )
    args._scheduler_stop = threading.Event()
    pending_jobs = PendingJobs(chapter_jobs, args.cpu_max_chars, args.gpu_short_first,
                               getattr(args, "cpu_segment_policy", "allow"))
    pending_jobs.planning = len(inputs) > 1
    planning_error = None
    debug_log(args.debug, lambda: f"pending_jobs_initialized={len(pending_jobs)} total_chunks={total_chunks}")
    batch_started_at = time.time()
    worker_errors = []

    def supervise(worker, *params):
        try:
            run_worker(worker, *params)
        except Exception as exc:
            with scheduler_condition:
                worker_errors.append({"worker": worker.name, "error": repr(exc)})
                scheduler_condition.notify_all()
            print(f"[batch:worker-error] worker={worker.name} error={exc!r}", flush=True)
        finally:
            with scheduler_condition:
                statuses[worker.name] = WorkerStatus(retired=True)
                scheduler_condition.notify_all()

    threads = [
        threading.Thread(
            target=supervise,
            args=(worker, pending_jobs, args, runner_log, runtime.python_exe, runtime.script_path, len(chapter_jobs), total_chunks, statuses, counters, scheduler_condition, batch_started_at, worker_temp_dirs, chapter_cache_map, None),
            daemon=True,
        )
        for worker in workers
    ]
    try:
        for thread in threads:
            thread.start()
        try:
            for queued, completed, caches in plans:
                skipped_jobs.extend(completed)
                chapter_jobs.extend(queued)
                total_chunks += sum(job.estimated_chunks for job in queued)
                with scheduler_condition:
                    chapter_cache_map.update(caches)
                    counters.update(total_jobs=len(chapter_jobs), total_chunks=total_chunks)
                for start in range(0, len(queued), 64):
                    with scheduler_condition:
                        for job in queued[start:start + 64]:
                            pending_jobs.append(job)
                        scheduler_condition.notify_all()
        except KeyboardInterrupt:
            args._scheduler_stop.set()
            raise
        except Exception as exc:
            planning_error = exc
            print(f"[batch:scan] failed: {exc}", flush=True)
        finally:
            with scheduler_condition:
                pending_jobs.planning = False
                scheduler_condition.notify_all()
        for thread in threads:
            thread.join()
    except KeyboardInterrupt:
        with scheduler_condition:
            args._scheduler_stop.set()
            scheduler_condition.notify_all()
        terminate_all_active_processes(force=False)
        if not wait_for_active_processes(timeout_seconds=10.0):
            terminate_all_active_processes(force=True)
        for thread in threads:
            thread.join()
        print("[batch] interrupted | resume from available worker checkpoints", flush=True)
        done_jobs = counters["done"]
        failed_jobs = counters["failed"]
        pending_count = max(len(pending_jobs), len(chapter_jobs) - done_jobs - failed_jobs, 0)
        append_runner_log(
            runner_log,
            {
                "ts": timestamp(),
                "event": "batch_interrupt",
                "inputs": len(inputs),
                "done": done_jobs,
                "failed": failed_jobs,
                "pending": pending_count,
                "exit_code": 130,
            },
        )
        return 130
    finally:
        controls_stop.set()
        if controls_thread is not None:
            controls_thread.join(timeout=1.0)

    done_jobs = counters["done"]
    failed_jobs = counters["failed"]
    pending_count = max(len(pending_jobs), len(chapter_jobs) - done_jobs - failed_jobs, 0)
    exit_code = 2 if planning_error else int(bool(failed_jobs or pending_count or worker_errors))
    print(
        f"[batch] finished | done {done_jobs}/{len(chapter_jobs)} | "
        f"failed {failed_jobs} | pending {pending_count}",
        flush=True,
    )

    append_runner_log(
        runner_log,
        {
            "ts": timestamp(),
            "event": "batch_finish",
            **({"worker_errors": worker_errors} if worker_errors else {}),
            **({"planning_error": str(planning_error)} if planning_error else {}),
            "inputs": len(inputs),
            "chapter_jobs": len(chapter_jobs),
            "done": done_jobs,
            "failed": failed_jobs,
            "pending": pending_count,
            "exit_code": exit_code,
        },
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
