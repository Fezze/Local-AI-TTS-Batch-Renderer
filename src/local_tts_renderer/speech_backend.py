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
            return languages

        @classmethod
        def is_available(cls):
            return True

    return Backend


def make_backend(lang, diagnostics):
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    cls = _backend_type(str(EspeakWrapper.library()), str(getattr(EspeakWrapper, "_ESPEAK_DATA_PATH", None)))
    backend = cls(lang, preserve_punctuation=True, with_stress=True)
    backend._punctuator = Punctuation(backend._punctuator)
    if not diagnostics:
        backend._words_mismatch = SimpleNamespace(count_text=lambda _: None,
                                                  count_phonemized=lambda *_: None,
                                                  process=lambda lines: lines)
    return backend
