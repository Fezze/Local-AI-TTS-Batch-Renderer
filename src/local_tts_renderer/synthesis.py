"""Kokoro 0.4.7 input adapter. Keep voice lookup and constant inputs outside the hot path."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from collections import OrderedDict
from copy import copy
from threading import Lock
import numpy as np


class Synthesis:
    def __init__(self, engine, runner, args):
        self.runner = runner
        self.args = copy(args)
        # Kokoro.from_session stores a second strong reference to the GPU session.
        # Only the tokenizer, voice archive and splitter are needed by the adapter.
        if getattr(engine, "sess", None) is runner.session:
            engine = copy(engine)
            engine.sess = None
        self._load_voice = engine.get_voice_style
        self.voice = None
        self.missing_voice = False
        self.tokenizer = engine.tokenizer
        if not 0.5 <= args.speed <= 2.0:
            raise ValueError("Speed should be between 0.5 and 2.0")
        self.split = engine._split_phonemes
        self.lock = Lock()
        names = {node.name for node in runner.session.get_inputs()}
        self.modern = "input_ids" in names
        if names != {"input_ids" if self.modern else "tokens", "style", "speed"}:
            raise ValueError(f"Unsupported Kokoro inputs: {sorted(names)}")
        self.speed = (np.array([args.speed], dtype=np.int32) if self.modern
                      else np.ones(1, dtype=np.float32) * args.speed)
        if self.modern and int(args.speed) != args.speed:
            print(f"[run:warning] Kokoro input_ids uses integer speed {int(args.speed)} for {args.speed}", flush=True)
        self.speed.flags.writeable = False
        self.cache = OrderedDict()
        self.cache_lock = Lock()

    @property
    def sess(self):
        return self.runner.session

    def prepare(self, text, lang):
        key = text, lang
        with self.cache_lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        with self.lock:
            with self.cache_lock:
                if key in self.cache:
                    return self.cache[key]
            batches = self._prepare(text, lang)
            if len(text) <= 4096 and len(batches) <= 16:
                with self.cache_lock:
                    self.cache[key] = batches
                    if len(self.cache) > 128:
                        self.cache.popitem(last=False)
            return batches

    def clear_cache(self):
        with self.cache_lock:
            self.cache.clear()

    def _prepare(self, text, lang):
        from kokoro_onnx.config import MAX_PHONEME_LENGTH
        if self.voice is None:
            if self.missing_voice:
                raise KeyError(self.args.voice)
            try:
                self.voice = self._load_voice(self.args.voice)
            except KeyError:
                self.missing_voice = True
                raise
            self._load_voice = None
        batches = []
        for ids in self.tokenizer.token_batches(text, lang, self.split, MAX_PHONEME_LENGTH):
            tokens = np.empty((1, len(ids) + 2), dtype=np.int64)
            tokens[0, 0] = tokens[0, -1] = 0
            tokens[0, 1:-1] = ids
            if len(ids) >= len(self.voice):
                raise ValueError("Voice archive lacks a style for this token count")
            style = self.voice[len(ids)]
            if self.modern:
                style = np.asarray(style, dtype=np.float32)
            tokens.flags.writeable = False
            style = style.view()
            style.flags.writeable = False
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
        if not parts:
            raise ValueError("No audio produced for this text")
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
        for pool in (self.prefetch, self.pool):
            if pool:
                pool.shutdown(wait=False, cancel_futures=True)
        self.stack.close()
        if isinstance(self.engine, Synthesis) and hasattr(self.engine, "cache"):
            self.engine.clear_cache()

    def ordered(self, chunks, synthesize, lang, check_cancelled=lambda: None):
        if not self.pool:
            for chunk in chunks:
                check_cancelled()
                yield chunk, synthesize(chunk)
            return
        futures, preparations = {}, {}
        submitted = 0
        # Include inputs queued behind busy inference lanes, especially the
        # immediate successor of a single busy lane.
        prepared = self.lanes
        for index, chunk in enumerate(chunks):
            check_cancelled()
            gpu = self.engine.runner.provider != "CPUExecutionProvider"
            depth = self.depth if gpu else 1
            while submitted < min(len(chunks), index + depth):
                item = chunks[submitted]
                futures[submitted] = self.pool.submit(synthesize, item)
                submitted += 1
            if self.prefetch and gpu:
                while prepared < min(len(chunks), submitted + self.ahead):
                    preparations[prepared] = self.prefetch.submit(self.engine.prepare, chunks[prepared].text, lang)
                    prepared += 1
            result = futures.pop(index).result()
            stale = preparations.pop(index, None)
            if stale is not None:
                stale.cancel()
            yield chunk, result
            del result
