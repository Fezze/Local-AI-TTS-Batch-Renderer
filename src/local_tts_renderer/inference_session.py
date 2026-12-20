"""Control the ONNX session without changing graph, weights or synthesis inputs."""
from contextlib import nullcontext
from copy import copy
import sys
from pathlib import Path
import os
import threading

from .execution_options import CPU, CUDA, OPTIONS
from .render_guard import file_lock


class ProviderFailure(RuntimeError):
    def __init__(self, reason):
        super().__init__(f"GPU_PROVIDER_FAILED: {reason}")


def provider_error(error):
    message = str(error).lower()
    return (isinstance(error, ProviderFailure) or type(error).__name__ == "EPFail"
            or any(marker in message for marker in (
                "execution provider failure", "cuda error", "cuda failure", "cuda_call",
                "cudnn_status_", "cublas_status_", "failed to load libonnxruntime_providers_cuda")))


def device_idle():
    # Preserve the native failure if the output pipe also closes during unwind.
    failing = sys.exc_info()[0] is not None
    try:
        print("[run:device] idle", flush=True)
    except OSError:
        if not failing:
            raise


def open_session(ort, path, provider, args):
    options = ort.SessionOptions()
    threads = args.cpu_intra_op_threads if provider == CPU else args.gpu_intra_op_threads
    if threads:
        options.intra_op_num_threads = threads
    if args.ort_spinning == "off":
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    providers = [provider]
    if provider == CUDA:
        config = dict(device_id=args.gpu_device_ids[0],
                      arena_extend_strategy=("kSameAsRequested" if args.gpu_arena_strategy == "requested"
                                             else "kNextPowerOfTwo"),
                      cudnn_conv_algo_search=args.gpu_cudnn_search.upper(),
                      cudnn_conv_use_max_workspace=int(args.gpu_max_workspace == "on"))
        if args.gpu_memory_limit_mb:
            config["gpu_mem_limit"] = args.gpu_memory_limit_mb * 1024 * 1024
        providers = [(provider, config)]
    directory = os.getenv("_LOCAL_TTS_BOOTSTRAP_DIR")
    gate = (file_lock(Path(directory) / f"{provider}-{args.gpu_device_ids[0]}.lock", wait=True)
            if directory and provider != CPU else nullcontext())
    with gate:
        if provider != CPU:
            print("[run:device] active", flush=True)
        try:
            session = ort.InferenceSession(str(path), sess_options=options, providers=providers, enable_fallback=0)
        finally:
            if provider != CPU:
                device_idle()
    session.disable_fallback()
    if session.get_providers()[:1] != [provider]:
        raise ProviderFailure(f"{provider} not active in {session.get_providers()}")
    if provider == CUDA and hasattr(session, "get_provider_options"):
        actual = session.get_provider_options().get(CUDA, {}).get("device_id")
        if actual is not None and int(actual) != args.gpu_device_ids[0]:
            raise ProviderFailure(f"Unexpected CUDA device {actual}")
    return session


class SessionRunner:
    """Do not mutate an ORT session while another inference is using it."""
    def __init__(self, ort, path, provider, args):
        self.args = copy(args)
        self.cpu_lane = threading.Lock()
        self.ort = ort
        self.path = path
        self.lock = threading.Condition()
        self.switching = False
        self.active = 0
        self.fallback_failure = None
        self.provider = provider
        try:
            self.session = open_session(ort, path, provider, args)
        except Exception as exc:
            if provider == CPU or isinstance(exc, (OSError, ValueError, TypeError)) or not provider_error(exc):
                raise
            self.fallback(exc)

    def fallback(self, error):
        if self.args.gpu_fallback_policy != "auto":
            if isinstance(error, ProviderFailure):
                raise error
            raise ProviderFailure(error) from error
        with self.lock:
            self.lock.wait_for(lambda: not self.switching)
            if self.fallback_failure is not None:
                raise RuntimeError(self.fallback_failure) from error
            if self.provider == CPU:
                return
            self.switching = True
        try:
            print(f"[run:fallback] {error!r}", flush=True)
            replacement = open_session(self.ort, self.path, CPU, self.args)
        except BaseException as exc:
            with self.lock:
                self.fallback_failure = f"CPU session initialization failed: {exc!r}"
                self.switching = False
                self.lock.notify_all()
            raise
        with self.lock:
            self.session = replacement
            self.provider = CPU
            self.switching = False
            self.lock.notify_all()
        print("[run:provider] CPUExecutionProvider", flush=True)

    def run(self, inputs):
        with self.lock:
            self.lock.wait_for(lambda: not self.switching)
            if self.fallback_failure is not None:
                raise RuntimeError(self.fallback_failure)
            session = self.session
            gpu = self.provider != CPU
            if gpu:
                if not self.active:
                    print("[run:device] active", flush=True)
                self.active += 1
        if gpu:
            try:
                return session.run(None, inputs)[0]
            except Exception as exc:
                if not provider_error(exc):
                    raise
                failure = exc
            finally:
                with self.lock:
                    self.active -= 1
                    if not self.active:
                        device_idle()
            del session
            self.fallback(failure)
        with self.cpu_lane:
            return self.session.run(None, inputs)[0]


def create_engine(ort, klass, model, voices, provider, args):
    from .worker_tokenizer import reuse_phonemizer
    args = copy(args)
    if not hasattr(klass, "from_session"):
        controls = ("gpu_device_ids", "gpu_memory_limit_mb", "gpu_arena_strategy",
                    "gpu_cudnn_search", "gpu_max_workspace", "gpu_intra_op_threads",
                    "gpu_fallback_policy", "gpu_session_mode", "gpu_inflight")
        if provider != CPU and any(
                getattr(args, name, OPTIONS[name.replace("_", "-")][0]) != OPTIONS[name.replace("_", "-")][0]
                for name in controls):
            raise ProviderFailure("Explicit GPU controls require Kokoro.from_session")
        engine = klass(str(model), str(voices))
        reuse_phonemizer(engine, diagnostics=getattr(args, "phoneme_diagnostics", "off") == "on")
        return engine
    from .synthesis import Synthesis
    # Programmatic CLI clients may predate the execution flags.
    for flag, (default, _, _) in OPTIONS.items():
        vars(args).setdefault(flag.replace("-", "_"), default)
    if not 0.5 <= args.speed <= 2.0:
        raise ValueError("Speed should be between 0.5 and 2.0")
    runner = SessionRunner(ort, model, provider, args)
    from .speech_backend import espeak_options
    engine = klass.from_session(runner.session, str(voices), **espeak_options())
    reuse_phonemizer(engine, diagnostics=args.phoneme_diagnostics == "on")
    return Synthesis(engine, runner, args)
