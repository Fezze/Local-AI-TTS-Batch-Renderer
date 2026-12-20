"""Shared CLI options for batch dispatch and individual sessions."""
import argparse
import math
import os
import threading

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return number


def auto(value):
    return 0 if value == "auto" else positive(value)


def native_count(value):
    number = auto(value)
    if number > 2147483647:
        raise argparse.ArgumentTypeError("value exceeds native integer range")
    return number


def devices(value):
    ids = tuple(int(device) for device in value.split(","))
    if max(ids) > 2147483647 or min(ids) < 0 or len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError("expected distinct nonnegative device IDs")
    return ids


def speech_speed(value):
    number = float(value)
    if not 0.5 <= number <= 2.0:
        raise argparse.ArgumentTypeError("speed must be between 0.5 and 2.0")
    return number


def voice_id(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("voice must not be empty")
    return value


def seconds(value):
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= threading.TIMEOUT_MAX:
        raise argparse.ArgumentTypeError("expected a finite nonnegative duration")
    return number


OPTIONS = {
    "gpu-device-ids": ((0,), devices, None),
    "gpu-memory-limit-mb": (0, native_count, None),
    "gpu-arena-strategy": ("power-of-two", str, ("power-of-two", "requested")),
    "gpu-cudnn-search": ("exhaustive", str, ("exhaustive", "heuristic", "default")),
    "gpu-max-workspace": ("on", str, ("on", "off")),
    "gpu-intra-op-threads": (0, native_count, None),
    "cpu-intra-op-threads": (0, native_count, None),
    "ort-spinning": ("off", str, ("on", "off")),
    "gpu-prefetch-chunks": (2, int, range(9)),
    "audio-queue-depth": (1, int, range(1, 9)),
    "gpu-inflight": (1, int, range(1, 5)),
    "gpu-fallback-policy": ("auto", str, ("auto", "strict", "retry")),
    "gpu-session-mode": ("isolated", str, ("isolated", "shared")),
    "phoneme-diagnostics": ("off", str, ("on", "off")),
}


HELP = {
    "gpu-device-ids": "Distinct CUDA ordinals, comma separated. A single render uses the first.",
    "gpu-memory-limit-mb": "CUDA arena cap per session in MiB, or auto.",
    "gpu-arena-strategy": "CUDA arena growth strategy.",
    "gpu-cudnn-search": "cuDNN convolution algorithm search mode.",
    "gpu-max-workspace": "Allow maximum cuDNN workspace.",
    "gpu-intra-op-threads": "CPU threads per accelerator session, or auto.",
    "cpu-intra-op-threads": "Threads per CPU session, or auto.",
    "ort-spinning": "Allow ONNX Runtime worker threads to spin while idle.",
    "gpu-prefetch-chunks": "Additional chunks to prepare ahead of inference, 0 disables.",
    "audio-queue-depth": "Extra chunks buffered for ordered output.",
    "gpu-inflight": "Concurrent calls per session. Shared mode uses at least the assigned lane count.",
    "gpu-fallback-policy": "Auto permits CPU takeover, retry delegates recovery to batch, strict requires the first provider.",
    "gpu-session-mode": "Batch shared mode groups up to four CUDA lanes on each device.",
    "phoneme-diagnostics": "Enable phonemizer word mismatch diagnostics.",
}


def add_options(parser, batch=False):
    group = parser.add_argument_group("Execution and buffering")
    for flag, (default, convert, choices) in OPTIONS.items():
        group.add_argument("--" + flag, type=convert, choices=choices, default=default, help=HELP[flag])
    if batch:
        group.add_argument("--gpu-idle-release-seconds", type=seconds, default=0)
        group.add_argument("--gpu-large-chapter-threshold", type=positive, default=12000)
        group.add_argument("--cpu-segment-policy", choices=("allow", "budget"), default="allow")
        group.add_argument("--warmup-policy", choices=("always", "persistent", "long", "off"), default="always")


def worker_options(args, worker):
    options = []
    for flag, (default, _, _) in OPTIONS.items():
        value = getattr(args, flag.replace("-", "_"), default)
        if flag == "gpu-device-ids":
            value = (worker.device_id,)
        elif flag == "gpu-inflight":
            value = max(value, worker.lanes)
        elif flag.endswith("intra-op-threads") and not value:
            value = getattr(args, "_thread_budget", 0)
        if value != default:
            options.extend(["--" + flag, ",".join(map(str, value)) if isinstance(value, tuple) else str(value)])
    return options


def thread_budget(count):
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            available = min(available, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, available // max(1, count))


def warmup(args, job):
    policy = getattr(args, "warmup_policy", "always")
    if policy == "off" or (policy == "persistent" and getattr(args, "worker_mode", "") != "persistent"):
        return ""
    if policy == "long" and job.estimated_chunks <= 3 and getattr(args, "worker_mode", "") != "persistent":
        return ""
    return args.warmup_text


def effective_limit(args, value):
    secondary = getattr(args, "max_phoneme_chars", 0)
    return min(value, secondary) if secondary else value


def worker_environment(args, worker, directory, package_root):
    env = os.environ.copy()
    inherited = env.get("PYTHONPATH", "").split(os.pathsep)
    env["PYTHONPATH"] = os.pathsep.join([package_root, *(p for p in inherited if p and p != package_root)])
    for key in ("_LOCAL_TTS_VERIFIED_ASSETS", "LOCAL_TTS_REPORT_EACH_CHUNK", "LOCAL_TTS_DEBUG"):
        env.pop(key, None)
    if hasattr(args, "_verified_assets"):
        env["_LOCAL_TTS_VERIFIED_ASSETS"] = args._verified_assets
    env["ONNX_PROVIDER"] = worker.provider
    env.pop("_LOCAL_TTS_BOOTSTRAP_DIR", None)
    env.pop("_LOCAL_TTS_GPU_ASSIGNED", None)
    if worker.provider != CPU:
        env["_LOCAL_TTS_GPU_ASSIGNED"] = "1"
        if args.serialize_gpu_bootstrap:
            env["_LOCAL_TTS_BOOTSTRAP_DIR"] = str(directory.parent)
    env["PYTHONUTF8"] = env["PYTHONUNBUFFERED"] = "1"
    if getattr(args, "worker_progress_timeout_seconds", 0) > 0:
        env["LOCAL_TTS_REPORT_EACH_CHUNK"] = "1"
    for key in ("TMPDIR", "TEMP", "TMP", "LOCAL_TTS_TEMP_DIR"):
        env[key] = str(directory)
    if args.debug:
        env["LOCAL_TTS_DEBUG"] = "1"
    return env
