"""Cross-process output ownership and validation before replacing any audio."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from functools import wraps
from hashlib import sha256
from inspect import signature
import math
import os
import re
from pathlib import Path, PureWindowsPath

from .document_helpers import sanitize_filename_component
from .part_naming import split_numbered_title


def validate_output_names(subdir: str | None, name: str | None) -> None:
    for value, single in ((subdir, False), (name, True)):
        if value is None:
            continue
        parts = value.replace("\\", "/").split("/")
        if (PureWindowsPath(value).anchor or (single and len(parts) != 1)
                or any(not part.strip(" .") or part.endswith((" ", "."))
                       or any(c in '<>:"|?*' or ord(c) < 32 for c in part)
                       for part in parts)):
            raise ValueError(f"Invalid output {'name' if single else 'subdirectory'}: {value!r}")


def validate_settings(*, speed, max_chars, max_phoneme_chars, max_part_minutes,
                      silence_ms, max_parts_per_run=0, heartbeat_seconds=0, **_):
    for name, value in (("speed", speed), ("max-chars", max_chars), ("max-part-minutes", max_part_minutes)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name} must be finite and positive")
    for name, value in (("max-phoneme-chars", max_phoneme_chars), ("silence-ms", silence_ms),
                        ("max-parts-per-run", max_parts_per_run), ("heartbeat-seconds", heartbeat_seconds)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name} must be finite and nonnegative")


@contextmanager
def file_lock(path: Path, *, shared=False, wait=False):
    """Hold the descriptor for the entire operation. Never unlink a live lock."""
    if path.is_symlink():
        raise ValueError(f"Invalid lock: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import ctypes
            import msvcrt
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
            overlapped = (ctypes.c_void_p * 5)()
            flags = (0 if shared else 2) | (0 if wait else 1)
            if not kernel.LockFileEx(handle, flags, 0, 1, 0, ctypes.byref(overlapped)):
                raise BlockingIOError(f"Output in use: {path}") from ctypes.WinError(ctypes.get_last_error())
            try:
                yield
            finally:
                kernel.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(overlapped))
        else:
            import fcntl
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            try:
                fcntl.flock(stream, mode if wait else mode | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BlockingIOError(f"Output in use: {path}") from exc
            yield


@contextmanager
def output_lease(base: Path, root: Path, stem: str | None):
    validate_output_names(None, stem)
    relative = root.relative_to(base)
    if not relative.parts or ".." in relative.parts:
        raise ValueError("Output must be a subdirectory of the output root")
    for prefix in (base, base / "mp3", base / "wav"):
        target = prefix / relative
        if not target.resolve().is_relative_to(base.resolve()) or target.resolve() != base.resolve() / target.relative_to(base):
            raise ValueError(f"Output directory escapes the output root or uses a symlink: {target}")
    locks = base / ".cache" / "locks"
    if locks.resolve() != base.resolve() / ".cache" / "locks":
        raise ValueError("Unsafe output lock directory")

    def lock(key, shared=False):
        digest = sha256(key.casefold().encode()).hexdigest()
        return file_lock(locks / (digest + ".lock"), shared=shared)

    with ExitStack() as stack:
        stack.enter_context(lock("source/" + relative.parts[0], shared=bool(stem)))
        if stem:
            # A whole chapter can publish the same files as its numbered children.
            # Siblings share the parent lease but exclusively own their own stem.
            def job_key(title):
                compact = re.sub(r"\s*-\s*", "-", sanitize_filename_component(title))
                return "job/" + (relative / compact).as_posix()

            numbered = split_numbered_title(stem)
            if numbered:
                number, title = numbered
                parent = number.rpartition("-")[0]
                parent_stem = f"{parent}-{title}" if parent else title
                stack.enter_context(lock(job_key(parent_stem), shared=True))
            stack.enter_context(lock(job_key(stem)))
        yield


def guarded_render(function):
    parameters = signature(function)

    @wraps(function)
    def guarded(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        bound.apply_defaults()
        options = bound.arguments
        validate_settings(**options)
        root = options["output_root"]
        base = options["base_output_dir"]
        relative = root.relative_to(base)
        if not root.is_absolute():
            options["base_output_dir"] = base.absolute()
            options["output_root"] = root.absolute()
        for directory in options["group_dir_map"].values():
            if str(directory) != ".":
                validate_output_names(str(directory), None)
            if any((prefix / relative / directory).resolve() != prefix.resolve() / relative / directory
                   for prefix in (base, base / "wav", base / "mp3")):
                raise ValueError("Invalid output group directory")
        with output_lease(base, root, options["final_stem_override"]):
            return function(*bound.args, **bound.kwargs)
    return guarded
