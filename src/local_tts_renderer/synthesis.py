"""Kokoro 0.4.7 input adapter. Keep voice lookup and constant inputs outside the hot path."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from threading import Lock
import numpy as np


class Synthesis:
    def __init__(self, engine, runner, args):
        self.runner = runner
        self.args = args
        self._load_voice = engine.get_voice_style
        self.voice = None
        self.tokenizer = engine.tokenizer
        if not 0.5 <= args.speed <= 2.0:
            raise ValueError("Speed should be between 0.5 and 2.0")
        self.split = type(engine)._split_phonemes
        self.lock = Lock()
        self.modern = any(node.name == "input_ids" for node in runner.session.get_inputs())
        self.speed = (np.array([args.speed], dtype=np.int32) if self.modern
                      else np.ones(1, dtype=np.float32) * args.speed)
        self.prepare_cached = lru_cache(maxsize=128)(self._prepare)

    @property
    def sess(self):
        return self.runner.session

    def prepare(self, text, lang):
        with self.lock:
            return self.prepare_cached(text, lang)

    def _prepare(self, text, lang):
        from kokoro_onnx.config import MAX_PHONEME_LENGTH
        if self.voice is None:
            self.voice = self._load_voice(self.args.voice)
            self._load_voice = None
        batches = []
        def split(phonemes):
            return self.split(self, phonemes)
        for ids in self.tokenizer.token_batches(text, lang, split, MAX_PHONEME_LENGTH):
            tokens = np.empty((1, len(ids) + 2), dtype=np.int64)
            tokens[0, 0] = tokens[0, -1] = 0
            tokens[0, 1:-1] = ids
            style = self.voice[len(ids)]
            if self.modern:
                style = np.asarray(style, dtype=np.float32)
            batches.append({"input_ids" if self.modern else "tokens": tokens,
                            "style": style, "speed": self.speed})
        return batches

    def create(self, text, voice, speed, lang, trim):
        from kokoro_onnx.config import SAMPLE_RATE
        from kokoro_onnx.trim import trim as trim_audio
        if voice != self.args.voice or speed != self.args.speed:
            raise ValueError("Session synthesis settings changed")
        parts = []
        for inputs in self.prepare(text, lang):
            audio = self.runner.run(inputs)
            parts.append(trim_audio(audio)[0] if trim else audio)
        return (parts[0] if len(parts) == 1 else np.concatenate(parts)), SAMPLE_RATE


class Pipeline:
    """Only the ordered consumer may write files or advance checkpoints."""
    def __init__(self, engine):
        self.engine = engine
        self.stack = ExitStack()
        self.pool = self.prefetch = None
        if isinstance(engine, Synthesis):
            args = engine.args
            gpu = engine.runner.provider != "CPUExecutionProvider"
            self.lanes = args.gpu_inflight if gpu else 1
            self.depth = self.lanes + args.audio_queue_depth
            self.ahead = args.gpu_prefetch_chunks if gpu else 0
            if self.ahead:
                self.prefetch = self._pool(1)
            self.pool = self._pool(self.lanes)

    def _pool(self, count):
        pool = ThreadPoolExecutor(count)
        self.stack.callback(pool.shutdown, wait=True, cancel_futures=True)
        return pool

    def close(self):
        self.stack.close()

    def ordered(self, chunks, synthesize, lang):
        if not self.pool:
            for chunk in chunks:
                yield chunk, synthesize(chunk)
            return
        futures, preparations = {}, {}
        submitted = 0
        # Include inputs queued behind busy inference lanes, especially the
        # immediate successor of a single busy lane.
        prepared = self.lanes
        for index, chunk in enumerate(chunks):
            while submitted < min(len(chunks), index + self.depth):
                item = chunks[submitted]
                futures[submitted] = self.pool.submit(synthesize, item)
                submitted += 1
            if self.prefetch:
                while prepared < min(len(chunks), submitted + self.ahead):
                    preparations[prepared] = self.prefetch.submit(self.engine.prepare, chunks[prepared].text, lang)
                    prepared += 1
            result = futures.pop(index).result()
            stale = preparations.pop(index, None)
            if stale is not None:
                stale.cancel()
            yield chunk, result
