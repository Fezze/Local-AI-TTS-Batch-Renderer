from __future__ import annotations

import argparse
import atexit
import ctypes
import json
import os
import tempfile
import threading
from functools import lru_cache
from .worker_session import session_timer
from .execution_options import speech_speed, voice_id
import time
from pathlib import Path

import requests

from .cli_models import (
    Chunk,
    DEFAULT_HEARTBEAT_SECONDS,
    DEFAULT_LANG,
    DEFAULT_MAX_CHARS,
    DEFAULT_MAX_PART_MINUTES,
    DEFAULT_SILENCE_MS,
    DEFAULT_SPEED,
    DEFAULT_TRIM_MODE,
    DEFAULT_VOICE,
)
from .defaults import (
    DEFAULT_MAX_PHONEME_CHARS,
    DEFAULT_MD_CHAPTER_HEADING_LEVEL,
    DEFAULT_MP3_ONLY,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WARMUP_TEXT,
)
from .model_bootstrap import ensure_file as _ensure_file
from .model_bootstrap import ensure_model_files as _ensure_model_files
from .providers import runtime_providers, resolve_provider

_ORT = None
_KOKORO_CLASS = None


def parse_args() -> argparse.Namespace:
    return argument_parser().parse_args()


@lru_cache(maxsize=1)
def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert English Markdown files to speech with Kokoro ONNX.")
    parser.add_argument("--input", nargs="+", help="Markdown file(s) to process.")
    parser.add_argument("--output-dir", "--out", dest="output_dir", default=DEFAULT_OUTPUT_DIR, help="Directory for generated audio and manifests.")
    parser.add_argument("--model-dir", default="models", help="Directory for Kokoro model files.")
    parser.add_argument("--voice", type=voice_id, default=DEFAULT_VOICE, help="Kokoro voice id, for example af_bella.")
    parser.add_argument("--lang", default=DEFAULT_LANG, help="Language code for Kokoro ONNX.")
    parser.add_argument("--speed", type=speech_speed, default=DEFAULT_SPEED, help="Speech speed multiplier.")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS, help="Max text characters per chunk.")
    parser.add_argument("--max-phoneme-chars", type=int, default=DEFAULT_MAX_PHONEME_CHARS, help="Secondary chunk size cap to avoid phoneme truncation.")
    parser.add_argument("--silence-ms", type=int, default=DEFAULT_SILENCE_MS, help="Silence inserted between chunks.")
    parser.add_argument("--max-part-minutes", type=float, default=DEFAULT_MAX_PART_MINUTES, help="Maximum duration per output audio file.")
    parser.add_argument("--keep-chunks", action="store_true", help="Write one WAV file per chunk.")
    parser.add_argument(
        "--mp3-only",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_MP3_ONLY,
        help="Write only MP3 output files and skip WAV files on disk.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files.")
    parser.add_argument("--fresh", action="store_true", help="Discard unfinished resume state and partial artifacts before rendering.")
    parser.add_argument("--wav-to-mp3", help="Convert an existing WAV file to MP3 without rerunning TTS.")
    parser.add_argument("--mp3-bitrate", type=int, default=192, help="MP3 bitrate in kbps for WAV to MP3 conversion.")
    parser.add_argument("--list-chapters", action="store_true", help="Print extracted chapter info and exit without generating audio.")
    parser.add_argument("--chapter-index", type=int, help="Render only one extracted chapter by 1-based index.")
    parser.add_argument("--chapter-text-start", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--chapter-text-end", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--chapter-cache", help="Verified document snapshot from the batch planner for this source and Markdown settings.")
    parser.add_argument("--output-subdir", help="Optional output subdirectory under --output-dir for chapter batch jobs.")
    parser.add_argument("--output-name", help="Optional base output name for chapter batch jobs.")
    parser.add_argument("--md-single-chapter", action="store_true", help="Treat Markdown input as one chapter instead of splitting on headings.")
    parser.add_argument(
        "--md-chapter-heading-level",
        type=int,
        choices=range(0, 5),
        default=DEFAULT_MD_CHAPTER_HEADING_LEVEL,
        metavar="0-4",
        help="Markdown chapter split depth: 0 auto, 1 '#', 2 '#/##', up to 4.",
    )
    parser.add_argument("--max-chapter-chars", type=int, default=0, help="Maximum character count per Markdown chapter. 0 disables extra splitting.")
    parser.add_argument("--trim-mode", choices=["full", "light", "off"], default=DEFAULT_TRIM_MODE, help="Silence trimming mode.")
    parser.add_argument("--heartbeat-seconds", type=float, default=DEFAULT_HEARTBEAT_SECONDS, help="Emit periodic heartbeat lines while rendering.")
    parser.add_argument("--providers", help="Comma-separated ONNX provider priority, for example CUDAExecutionProvider,CPUExecutionProvider.")
    parser.add_argument("--temp-dir", help="Optional temp directory used by runtime dependencies such as phonemizer.")
    parser.add_argument("--warmup-text", default=DEFAULT_WARMUP_TEXT, help="Optional short warmup text. Empty disables warmup.")
    parser.add_argument("--max-parts-per-run", type=int, default=0, help="Optional limit of closed parts per process run. 0 disables splitting.")
    from .execution_options import add_options
    add_options(parser)
    return parser


def is_debug_enabled() -> bool:
    value = os.environ.get("LOCAL_TTS_DEBUG", "").strip().lower()
    return value in {"1", "true", "yes", "on", "debug"}


def debug_trace(message: str) -> None:
    if not is_debug_enabled():
        return
    print(f"[run:debug {time.strftime('%H:%M:%S')}] {message}", flush=True)


def configure_runtime_temp_dir(output_dir: Path, temp_dir: str | None = None) -> Path:
    preferred = temp_dir or os.environ.get("LOCAL_TTS_TEMP_DIR") or os.environ.get("TEMP") or os.environ.get("TMP")
    if preferred:
        root = Path(preferred).expanduser().resolve()
    else:
        root = Path(tempfile.gettempdir()).resolve() / "local-tts-runtime"
    root.mkdir(parents=True, exist_ok=True)
    resolved = str(root)
    os.environ["TMPDIR"] = resolved
    os.environ["TEMP"] = resolved
    os.environ["TMP"] = resolved
    tempfile.tempdir = resolved
    return root


def enable_windows_espeak_fallback() -> None:
    if os.name != "nt":
        return
    try:
        from phonemizer.backend.espeak import api as espeak_api
    except Exception:
        return

    if getattr(espeak_api.EspeakAPI, "_local_tts_patch_enabled", False):
        return

    original_init = espeak_api.EspeakAPI.__init__
    original_delete = espeak_api.EspeakAPI._delete

    denied = set()

    def patched_init(self, library, data_path):
        key = (str(library).casefold(), str(data_path).casefold())
        if key not in denied:
            try:
                return original_init(self, library, data_path)
            except PermissionError:
                pass
        load_direct(self, library, data_path)
        denied.add(key)

    def load_direct(self, library, data_path):
        encoded_data_path = None if data_path is None else str(data_path).encode("utf-8")
        try:
            espeak_lib = ctypes.cdll.LoadLibrary(str(library))
            library_path = espeak_api.EspeakAPI._shared_library_path(espeak_lib)
            del espeak_lib
        except OSError as error:
            raise RuntimeError(f"failed to load espeak library: {str(error)}") from None

        self._library = ctypes.cdll.LoadLibrary(str(library_path))
        try:
            if self._library.espeak_Initialize(0x02, 0, encoded_data_path, 0) <= 0:
                raise RuntimeError("failed to initialize espeak shared library")
        except AttributeError:
            raise RuntimeError("failed to load espeak library") from None

        self._tempdir = tempfile.mkdtemp()
        atexit.register(self._delete_win32)
        self._library_path = library_path
        print(json.dumps({"espeak_copy_fallback": True, "library_path": str(library_path)}), flush=True)

    def patched_delete(library, tempdir):
        try:
            original_delete(library, tempdir)
        except Exception:
            return

    espeak_api.EspeakAPI.__init__ = patched_init
    espeak_api.EspeakAPI._delete = staticmethod(patched_delete)
    espeak_api.EspeakAPI._local_tts_patch_enabled = True


def report_chunk_completed(
    progress_state: dict, chunk: Chunk, chunk_started_at: float, total_chapters: int,
    position_in_chapter: int, total_chapter_chunks: int,
) -> None:
    """Only report completed audio after a successful writer call."""
    progress_state["completed_chunks"] += 1
    completed_chunks = progress_state["completed_chunks"]
    total_chunks = progress_state["total_chunks"]
    chapter_index = progress_state["chapter_index"]
    elapsed = progress_state["elapsed_offset"] + (time.time() - progress_state["started_at"])
    display_completed = min(completed_chunks, total_chunks) if total_chunks else completed_chunks
    avg_per_chunk = elapsed / completed_chunks if completed_chunks else 0.0
    eta_seconds = avg_per_chunk * max(total_chunks - display_completed, 0)
    chunk_elapsed = time.time() - chunk_started_at
    percent = (display_completed / total_chunks) * 100 if total_chunks else 100.0
    should_log = (
        os.environ.get("LOCAL_TTS_REPORT_EACH_CHUNK") == "1"
        or total_chunks <= 3 or position_in_chapter in (1, total_chapter_chunks)
        or chunk_elapsed >= 1.0
    )
    if should_log:
        print(
            f"[{display_completed}/{total_chunks}] {percent:5.1f}% "
            f"chapter={chapter_index}/{total_chapters} chunk={chunk.index} chars={len(chunk.text)} "
            f"chunk_time={chunk_elapsed:.1f}s elapsed={elapsed:.1f}s eta={eta_seconds:.1f}s",
            flush=True,
        )


def start_progress_heartbeat(progress_state: dict, interval_seconds: float):
    if interval_seconds <= 0:
        return threading.Event(), None

    def send():
        print(json.dumps({
            "heartbeat": True,
            "chapter_index": progress_state.get("chapter_index"),
            "chapter_title": progress_state.get("chapter_title"),
            "completed_chunks": progress_state.get("completed_chunks", 0),
            "total_chunks": progress_state.get("total_chunks", 0),
        }), flush=True)

    timer = session_timer()
    if timer is not None:
        return timer.schedule(interval_seconds, send), None
    stop_event = threading.Event()

    def emit():
        while not stop_event.wait(min(interval_seconds, threading.TIMEOUT_MAX)):
            send()

    thread = threading.Thread(target=emit, name="tts-heartbeat", daemon=True)
    thread.start()
    return stop_event, thread


def ensure_file(path: Path, url: str) -> None:
    _ensure_file(path, url)


def ensure_model_files(model_dir: Path) -> tuple[Path, Path]:
    return _ensure_model_files(model_dir, file_ensurer=ensure_file,
                               parent_verification=os.environ.get("_LOCAL_TTS_VERIFIED_ASSETS"))


_PRELOADED = None

def get_onnxruntime(*, preload=None):
    global _ORT, _PRELOADED
    if preload is None:
        preload = _ORT is None
    if _ORT is None:
        print("[run:bootstrap] loading onnxruntime...", flush=True)
        import onnxruntime as ort  # type: ignore

        _ORT = ort
    if preload and _PRELOADED is not _ORT:
        preload_dlls = getattr(_ORT, "preload_dlls", None)
        if callable(preload_dlls):
            try:
                preload_dlls(directory="")
                _PRELOADED = _ORT
            except Exception as exc:
                print(f"[run:warning] CUDA library preload failed: {exc!r}", flush=True)
    return _ORT


def get_kokoro_class():
    global _KOKORO_CLASS
    if _KOKORO_CLASS is None:
        print("[run:bootstrap] loading kokoro_onnx...", flush=True)
        from kokoro_onnx import Kokoro as KokoroClass  # type: ignore

        _KOKORO_CLASS = KokoroClass
    return _KOKORO_CLASS


def configure_onnx_provider(provider_priority: list[str] | None = None) -> str:
    ort = get_onnxruntime(preload=False)
    available = list(runtime_providers(ort.get_available_providers))
    requested = os.environ.get("ONNX_PROVIDER")
    requested_list = [requested] if requested else []
    resolution = resolve_provider(available=available, requested=requested_list, fallback=provider_priority)
    if resolution.selected in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
        get_onnxruntime(preload=True)
    return resolution.selected
