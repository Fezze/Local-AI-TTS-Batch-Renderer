"""Control the ONNX session without changing graph, weights or synthesis inputs."""
from contextlib import nullcontext
from pathlib import Path
import os
import threading

from .execution_options import CPU, CUDA, OPTIONS
from .render_guard import file_lock


class ProviderFailure(RuntimeError):
    def __init__(self, reason):
        super().__init__(f"GPU_PROVIDER_FAILED: {reason}")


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
        session = ort.InferenceSession(str(path), sess_options=options, providers=providers, enable_fallback=0)
    session.disable_fallback()
    if provider not in session.get_providers():
        raise ProviderFailure(f"{provider} not active in {session.get_providers()}")
    return session


class SessionRunner:
    """Do not mutate an ORT session while another inference is using it."""
    def __init__(self, ort, path, provider, args):
        self.args = args
        self.ort = ort
        self.path = path
        self.lock = threading.Lock()
        self.active = 0
        self.provider = provider
        try:
            self.session = open_session(ort, path, provider, args)
        except Exception as exc:
            if provider == CPU:
                raise
            self.fallback(exc)

    def fallback(self, error):
        if self.args.gpu_fallback_policy != "auto":
            raise ProviderFailure(error) from error
        with self.lock:
            if self.provider != CPU:
                print(f"[run:fallback] {error!r}", flush=True)
                self.session = open_session(self.ort, self.path, CPU, self.args)
                self.provider = CPU
                print("[run:provider] CPUExecutionProvider", flush=True)

    def run(self, inputs):
        with self.lock:
            session = self.session
            gpu = self.provider != CPU
            if gpu:
                self.active += 1
                if self.active == 1:
                    print("[run:device] active", flush=True)
        try:
            return session.run(None, inputs)[0]
        except Exception as exc:
            if not gpu or (type(exc).__name__ != "EPFail" and "execution provider failure" not in str(exc).lower()):
                raise
            self.fallback(exc)
            return self.session.run(None, inputs)[0]
        finally:
            if gpu:
                with self.lock:
                    self.active -= 1
                    if not self.active:
                        print("[run:device] idle", flush=True)


def create_engine(ort, klass, model, voices, provider, args):
    from .worker_tokenizer import reuse_phonemizer
    if not hasattr(klass, "from_session"):
        engine = klass(str(model), str(voices))
        reuse_phonemizer(engine)
        return engine
    from .synthesis import Synthesis
    # Programmatic CLI clients may predate the execution flags.
    for flag, (default, _, _) in OPTIONS.items():
        vars(args).setdefault(flag.replace("-", "_"), default)
    runner = SessionRunner(ort, model, provider, args)
    if provider != CPU:
        print("[run:device] idle", flush=True)
    engine = klass.from_session(runner.session, str(voices))
    reuse_phonemizer(engine, diagnostics=args.phoneme_diagnostics == "on")
    return Synthesis(engine, runner, args)
