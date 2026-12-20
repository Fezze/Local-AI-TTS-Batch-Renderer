"""Local adapters for phonemizer-fork's punctuation and diagnostic hooks."""
from collections import deque
from functools import lru_cache
from types import SimpleNamespace


class Punctuation:
    def __init__(self, original):
        self.original = original

    def preserve(self, lines):
        parts, marks = [], []
        for index, line in enumerate(lines):
            start = 0
            for match in self.original._marks_re.finditer(line):
                if match.start() > start:
                    parts.append(line[start:match.start()])
                end = match.end() == len(line)
                position = ("A" if end else "B") if not match.start() else ("E" if end else "I")
                marks.append((index, position, match.group()))
                start = match.end()
            if start < len(line):
                parts.append(line[start:])
        return parts, marks

    def restore(self, text, marks, separator, strip):
        pending = deque(text)
        output = []
        word = separator.word
        def finish(piece):
            return piece if strip or piece.endswith(word) else piece + word
        for i, (index, kind, punctuation) in enumerate(marks):
            while pending and len(output) < index:
                output.append(pending.popleft())
            if not pending:
                output.append("".join(m[2] for m in marks[i:]).replace(" ", word))
                return output
            left = pending.popleft().removesuffix(word)
            mark = punctuation.replace(" ", word)
            if kind == "E":
                output.append(finish(left + mark))
            elif kind == "A":
                pending.appendleft(left)
                output.append(finish(mark))
            elif kind == "B":
                pending.appendleft(mark + left)
            else:
                pending.appendleft(left + mark + (pending.popleft() if pending else ""))
        output.extend(finish(piece) for piece in pending)
        return output


@lru_cache(maxsize=4)
def _backend_type(library, data_path):
    from phonemizer.backend import EspeakBackend
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    probe = EspeakWrapper()
    version_info = probe.version
    languages = {v.language: v.name for v in probe.available_voices()}

    class Backend(EspeakBackend):
        @classmethod
        def version(cls):
            return version_info

        @classmethod
        def supported_languages(cls):
            return languages.copy()

        @classmethod
        def is_available(cls):
            return True

    return Backend


def make_backend(lang, diagnostics):
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    cls = _backend_type(str(EspeakWrapper.library()), str(getattr(EspeakWrapper, "_ESPEAK_DATA_PATH", None)))
    backend = cls(lang, preserve_punctuation=True, with_stress=True)
    if hasattr(getattr(backend, "_punctuator", None), "_marks_re"):
        backend._punctuator = Punctuation(backend._punctuator)
    hooks = getattr(backend, "_words_mismatch", None)
    if not diagnostics and all(callable(getattr(hooks, name, None))
                               for name in ("count_text", "count_phonemized", "process")):
        backend._words_mismatch = SimpleNamespace(count_text=lambda _: None,
                                                  count_phonemized=lambda *_: None,
                                                  process=lambda lines: lines)
    return backend


@lru_cache(maxsize=1)
def _short_data_directory(source):
    """Keep a private, real directory alive for the global eSpeak wrapper."""
    import os
    from pathlib import Path
    import shutil
    import tempfile

    base = Path(tempfile.gettempdir()).resolve()
    if os.name == "posix" and len(os.fsencode(base)) > 80:
        base = Path("/tmp")
    directory = tempfile.TemporaryDirectory(prefix="tts-", dir=base)
    target = Path(directory.name) / "espeak-ng-data"
    try:
        if len(os.fsencode(target.resolve())) > 120:
            raise RuntimeError("eSpeak needs a shorter temporary directory")
        shutil.copytree(source, target)
    except BaseException:
        directory.cleanup()
        raise
    return directory, str(target)


def espeak_options():
    """Avoid a native process exit when bundled eSpeak cannot use a long path.

    The wrapper resolves directory symlinks. A real directory is required.
    Keep the default library and the original phoneme data unchanged.
    """
    import os
    from pathlib import Path
    import espeakng_loader
    from kokoro_onnx.config import EspeakConfig

    source = Path(espeakng_loader.get_data_path()).resolve()
    if len(os.fsencode(source)) <= 120:
        return {}
    _, path = _short_data_directory(source)
    return {"espeak_config": EspeakConfig(data_path=path)}
