"""Reuse eSpeak inside one sequential worker without changing its phonemes."""
import os


class ReusableTokenizer:
    def __init__(self, original, diagnostics=False):
        self.diagnostics = diagnostics
        self.original = original
        self.language = None
        self.backend = None

    def __getattr__(self, name):
        return getattr(self.original, name)

    def phonemize(self, text, lang='en-us', norm=True):
        raw = self._raw(text, lang, norm)
        return ''.join(p for p in raw if p in self.original.vocab).strip()

    def token_batches(self, text, lang, split, limit):
        # Filter and encode in one lookup. The library may normalize spaces
        # around punctuation or split at a boundary, so align each output
        # slice with the original, falling back for rewritten slices.
        vocab = self.original.vocab
        chars, ids = [], []
        for char in self._raw(text, lang, True):
            token = vocab.get(char)
            if token is not None:
                chars.append(char)
                ids.append(token)
        source = ''.join(chars)
        start = 0
        for part in split(source.strip()):
            fragment = part[:limit]
            index = source.find(fragment, start)
            if index < 0:
                yield self.original.tokenize(fragment)
            else:
                start = index + len(fragment)
                yield ids[index:start]

    def _raw(self, text, lang, norm):
        from .speech_backend import make_backend
        from phonemizer.separator import default_separator
        from phonemizer.utils import list2str, str2list

        if norm:
            text = self.original.normalize_text(text)
        if self.backend is None or self.language != lang:
            self.backend = make_backend(lang, self.diagnostics)
            self.language = lang
        # Match phonemizer.phonemize's string-input/default-option processing.
        lines = [line.strip(os.linesep) for line in str2list(text) if line.strip()]
        result = self.backend.phonemize(lines, separator=default_separator, strip=False, njobs=1) if lines else []
        return list2str(result)


def reuse_phonemizer(kokoro, diagnostics=False):
    tokenizer = getattr(kokoro, 'tokenizer', None)
    if tokenizer is not None and not isinstance(tokenizer, ReusableTokenizer):
        kokoro.tokenizer = ReusableTokenizer(tokenizer, diagnostics)
