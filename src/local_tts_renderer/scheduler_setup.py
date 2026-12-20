from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from .document_helpers import slugify
from .providers import build_worker_provider_list, parse_provider_priority, probe_available_providers
from .scheduler_jobs import prepare_worker_temp_dirs
from .scheduler_logging import debug_log
from .scheduler_types import WorkerConfig
from .execution_options import CPU, CUDA, thread_budget, effective_limit


@dataclass(frozen=True)
class SchedulerRuntimeSetup:
    provider_priority: list[str]
    available_providers: list[str]
    worker_providers: list[str]
    workers: list[WorkerConfig]
    python_exe: Path
    script_path: Path
    runner_log: Path
    run_tmp_root: Path
    worker_temp_dirs: dict[str, Path]


def build_worker_configs(worker_providers: list[str], devices=(0,), shared=False) -> list[WorkerConfig]:
    workers: list[WorkerConfig] = []
    shared_workers = {}
    gpu_index = 0
    cpu_index = 0
    for provider in worker_providers:
        if provider == "CPUExecutionProvider":
            cpu_index += 1
            workers.append(WorkerConfig(name=f"cpu-{cpu_index}", provider=provider))
        else:
            gpu_index += 1
            device = devices[(gpu_index - 1) % len(devices)] if provider == CUDA else 0
            if shared and provider == CUDA and device in shared_workers:
                existing = shared_workers[device]
                existing.lanes = min(4, existing.lanes + 1)
                continue
            worker = WorkerConfig(name=f"gpu-{gpu_index}", provider=provider, device_id=device)
            workers.append(worker)
            if provider == CUDA:
                shared_workers[device] = worker
    return workers


def prepare_scheduler_runtime(args, inputs: list[Path], output_dir: Path) -> SchedulerRuntimeSetup:
    provider_priority = parse_provider_priority(args.providers)
    available_providers = probe_available_providers()
    print(
        f"[batch:providers] available_probe=runtime priority={provider_priority}",
        flush=True,
    )
    debug_log(args.debug, lambda: f"provider_probe_runtime_available={available_providers}")
    worker_providers = build_worker_provider_list(
        available=available_providers,
        gpu_workers=args.gpu_workers,
        cpu_workers=args.cpu_workers,
        provider_priority=provider_priority,
    )
    if (getattr(args, "gpu_fallback_policy", "auto") == "strict" and args.gpu_workers > 0
            and all(p == CPU for p in worker_providers)):
        raise ValueError("Strict GPU policy requires an available GPU provider")
    if getattr(args, "gpu_fallback_policy", "auto") == "strict" and args.gpu_workers > 0:
        if provider_priority[0] != worker_providers[0]:
            raise ValueError(f"Strict GPU provider unavailable: {provider_priority[0]}")
    workers = build_worker_configs(worker_providers, getattr(args, "gpu_device_ids", (0,)),
                                   getattr(args, "gpu_session_mode", "") == "shared")
    devices = getattr(args, "gpu_device_ids", (0,))
    used = {worker.device_id for worker in workers if worker.provider == CUDA}
    if used and len(used) < len(devices):
        print(f"[batch:gpu] unused CUDA device IDs={sorted(set(devices) - used)}", flush=True)
    if not used and (devices != (0,) or getattr(args, "gpu_session_mode", "") == "shared"):
        print("[batch:gpu] CUDA device IDs and shared sessions require a CUDA worker", flush=True)
    if args.providers and not set(provider_priority).intersection(available_providers):
        print(f"[batch:providers] no requested provider available, using {worker_providers}", flush=True)
    if sum(w.lanes for w in workers) < len(worker_providers):
        print("[batch:gpu] Shared sessions support at most four lanes per device", flush=True)
    for worker in workers:
        if worker.provider == CUDA:
            print(f"[batch:gpu] worker={worker.name} device={worker.device_id} lanes={worker.lanes}", flush=True)
    worker_providers = [w.provider for w in workers]
    args._thread_budget = thread_budget(len(workers))
    if hasattr(args, "gpu_large_chapter_max_chars"):
        from .scheduler_jobs import gpu_limit
        caps = [effective_limit(args, gpu_limit(args, large)) for large in (False, True)]
        for kind, requested, actual in zip(("small", "large"),
                (args.gpu_small_chapter_max_chars, args.gpu_large_chapter_max_chars), caps):
            if requested < actual:
                print(f"[batch:gpu] {kind} requested={requested} raised_to_floor={actual}", flush=True)
        print(f"[batch:gpu] small_limit={caps[0]} large_limit={caps[1]} "
              f"same_effective_limit={caps[0] == caps[1]} gpu_threads={getattr(args, 'gpu_intra_op_threads', 0) or args._thread_budget} "
              f"cpu_threads={getattr(args, 'cpu_intra_op_threads', 0) or args._thread_budget}", flush=True)
    from .model_bootstrap import verified_assets
    args._output_path = str(output_dir)
    if hasattr(args, "model_dir"):
        args._model_path = str(Path(args.model_dir).resolve())
        args._verified_assets = verified_assets(Path(args._model_path))
    run_tmp_root, worker_temp_dirs = prepare_worker_temp_dirs(workers)
    python_exe = Path(sys.executable)
    script_path = Path(__file__).resolve().with_name("cli.py")
    runner_log = (output_dir / slugify(inputs[0].stem) / "runner.jsonl") if len(inputs) == 1 else (output_dir / "runner.jsonl")
    debug_log(args.debug, lambda: f"python_exe={python_exe} script_path={script_path}")
    return SchedulerRuntimeSetup(
        provider_priority=provider_priority,
        available_providers=available_providers,
        worker_providers=worker_providers,
        workers=workers,
        python_exe=python_exe,
        script_path=script_path,
        runner_log=runner_log,
        run_tmp_root=run_tmp_root,
        worker_temp_dirs=worker_temp_dirs,
    )


def log_scheduler_runtime(args, runtime: SchedulerRuntimeSetup) -> None:
    print(f"[batch:workers] {', '.join(f'{w.name}:{w.provider}' for w in runtime.workers)}", flush=True)
    print(f"[batch:runtime] runner_log={runtime.runner_log} tmp_root={runtime.run_tmp_root}", flush=True)
    debug_log(args.debug, lambda: f"provider_order_resolved={runtime.worker_providers}")


__all__ = [
    "SchedulerRuntimeSetup",
    "build_worker_configs",
    "log_scheduler_runtime",
    "prepare_scheduler_runtime",
]
