"""Ordering, backpressure, adapter parity and allocation regressions."""
from contextlib import contextmanager
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from local_tts_renderer.cli_part_writer import OutputPartWriter
from local_tts_renderer.execution_options import CUDA
from local_tts_renderer.synthesis import Pipeline, Synthesis
from local_tts_renderer.worker_tokenizer import ReusableTokenizer


def test_fast_token_batches_match_original():
    from kokoro_onnx import Kokoro
    from kokoro_onnx.tokenizer import Tokenizer
    from kokoro_onnx.config import MAX_PHONEME_LENGTH
    engine = Kokoro.__new__(Kokoro)
    original = Tokenizer()
    fast = ReusableTokenizer(original)
    for text in ("x" * 700, "Hello! How are you?", "‘Hello,’ said Jones.\n...\nHello again.", "A, B, C?!",
                 "This is an English sentence. " * 35, "UK & US; cost $2,000.50.", "   ", "!!!"):
        reference = original.phonemize(text, 'en-us')
        assert fast.phonemize(text) == reference
        encoded = list(fast.token_batches(text, 'en-us', engine._split_phonemes, MAX_PHONEME_LENGTH))
        assert encoded == [original.tokenize(p[:MAX_PHONEME_LENGTH]) for p in engine._split_phonemes(reference)]
    for lang in ("en-gb", "en-us"):
        reference = original.phonemize("Switch language.", lang)
        actual = fast.token_batches("Switch language.", lang, engine._split_phonemes, MAX_PHONEME_LENGTH)
        assert list(actual) == [original.tokenize(p) for p in engine._split_phonemes(reference)]


@pytest.mark.parametrize("modern", [False, True])
def test_adapter_reuses_voice_input_metadata_and_prepared_batches(modern):
    loaded, looked_up, prepared = [], [], []
    audio = np.arange(32, dtype=np.float32)
    class Engine:
        def get_voice_style(self, voice):
            loaded.append(voice)
            return np.arange(12, dtype=np.float32).reshape(4, 3)

        def _split_phonemes(self, text):
            return [text]

        def token_batches(self, text, lang, split, limit):
            prepared.append((text, lang))
            yield [4, 8]

    engine = Engine()
    engine.tokenizer = engine
    def inputs():
        looked_up.append(True)
        return [SimpleNamespace(name=name) for name in ('input_ids' if modern else 'tokens', 'speed', 'style')]
    feeds = []
    runner = SimpleNamespace(session=SimpleNamespace(get_inputs=inputs),
                             run=lambda feed: feeds.append(feed) or audio)
    adapter = Synthesis(engine, runner, SimpleNamespace(voice="one", speed=0.9))
    for _ in range(2):
        samples, rate = adapter.create('word', 'one', 0.9, 'en-us', False)
        assert samples is audio and rate == 24000
    assert loaded == ["one"] and looked_up == [True] and prepared == [('word', 'en-us')]
    assert feeds[0] is feeds[1]
    tokens = feeds[0]['input_ids' if modern else 'tokens']
    assert tokens.dtype == np.int64 and tokens.tolist() == [[0, 4, 8, 0]]
    assert feeds[0]["speed"].tolist() == pytest.approx([0 if modern else 0.9])
    adapter.prepare("word", "en-gb")
    assert prepared[-1] == ("word", "en-gb")
    for i in range(128):
        adapter.prepare(str(i), "en-us")
    assert ("word", "en-us") not in adapter.cache
    assert feeds[0]['style'].tolist() == [6, 7, 8]
    assert feeds[0]['speed'].dtype == (np.int32 if modern else np.float32)


@contextmanager
def pipeline(prepare, lanes=2):
    engine = Synthesis.__new__(Synthesis)
    engine.runner = SimpleNamespace(provider=CUDA)
    engine.args = SimpleNamespace(gpu_inflight=lanes, audio_queue_depth=1, gpu_prefetch_chunks=1)
    engine.prepare = prepare
    stream = Pipeline(engine)
    try:
        yield stream
    finally:
        stream.close()


def test_out_of_order_inference_ordered_output_and_prefetch():
    other = threading.Event()
    prefetched = threading.Event()
    started = []
    def render(chunk):
        started.append(chunk.text)
        if chunk.text == "0":
            assert other.wait(5) and prefetched.wait(5)
        elif chunk.text == "1":
            other.set()
        return chunk.text
    chunks = [SimpleNamespace(text=str(i)) for i in range(7)]
    with pipeline(lambda text, lang: prefetched.set() if text == "3" else None) as stream:
        pending = stream.ordered(chunks, render, "en-us")
        assert next(pending) == (chunks[0], "0")
        assert set(started) <= {"0", "1", "2"}
        assert list(pending) == [(c, c.text) for c in chunks[1:]]
        assert sorted(started) == [c.text for c in chunks]
    assert all(not thread.is_alive() for thread in stream.pool._threads | stream.prefetch._threads)


def test_failure_is_delivered_after_previous_audio_and_drains():
    def render(chunk):
        if chunk.text == "2":
            raise ValueError("bad chunk")
        return chunk.text
    chunks = [SimpleNamespace(text=str(i)) for i in range(9)]
    with pipeline(lambda *_: None) as stream:
        pending = stream.ordered(chunks, render, "en-us")
        assert [next(pending)[1], next(pending)[1]] == ["0", "1"]
        with pytest.raises(ValueError, match="bad chunk"):
            next(pending)
    assert all(not thread.is_alive() for thread in stream.pool._threads | stream.prefetch._threads)


def test_pcm_matches_original_and_preserves_input():
    import io
    writer = OutputPartWriter.__new__(OutputPartWriter)
    writer.encoder = SimpleNamespace(encode=lambda data: data)
    writer.wav_file = None
    writer.mp3_handle = io.BytesIO()
    writer.sample_rate = 24000
    writer.samples_written = 0
    samples = np.linspace(-1.2, 1.2, 1001, dtype=np.float32)
    reference = samples.copy()
    writer.write_audio(samples)
    storage = writer._pcm
    writer.write_silence(30)
    writer.write_audio(samples[:100])
    assert storage is writer._pcm
    assert writer._silence(30) is writer._silence(30)
    assert np.array_equal(reference, samples)
    expected = np.concatenate([samples, np.zeros(30, dtype=np.float32), samples[:100]])
    assert writer.mp3_handle.getvalue() == (np.clip(expected, -1, 1)*32767).astype(np.int16).tobytes()
    assert writer.samples_written == len(expected)


def test_single_tag_save_and_metadata_round_trip(tmp_path, monkeypatch):
    from mutagen.id3 import ID3
    from local_tts_renderer.cli_audio_utils import write_mp3_tags
    path = tmp_path / 'part.mp3'
    path.write_bytes(b'payload')
    saved = []
    save = ID3.save
    def capture(self, *args, **kwargs):
        saved.append(True)
        return save(self, *args, **kwargs)
    monkeypatch.setattr(ID3, 'save', capture)
    metadata = SimpleNamespace(source_title="Book", author="Author", published_date="2025", publisher="Press")
    write_mp3_tags(path, "Title", 7, metadata, "Album")
    assert saved == [True]
    tags = ID3(path)
    assert [str(tags[k]) for k in ('TIT2', 'TRCK', 'TALB', 'TPUB', 'TPE1', 'TPE2', 'TDRC')] == [
        "Title", "7", "Album", "Press", "Author", "Author", "2025"]
    assert tags.getall('COMM')[0].text == ['Book']
    assert path.read_bytes().endswith(b'payload')


def test_single_gpu_lane_prepares_immediate_successor():
    next_ready = threading.Event()
    def render(chunk):
        if chunk.text == "A":
            assert next_ready.wait(5)
        return chunk.text
    chunks = [SimpleNamespace(text=value) for value in "AB"]
    with pipeline(lambda text, lang: next_ready.set() if text == "B" else None, lanes=1) as stream:
        assert [item for _, item in stream.ordered(chunks, render, "en-us")] == ["A", "B"]


def test_punctuation_hooks_and_diagnostic_opt_in():
    from phonemizer.punctuation import Punctuation
    from phonemizer.separator import default_separator
    from local_tts_renderer import speech_backend
    original = Punctuation()
    fast = speech_backend.Punctuation(original)
    for lines in [['One. Two?!', '“A”!?', '...'], ['?', 'Hello.', 'A, B, C!'], ['.', '!', '?']]:
        pieces, marks = original.preserve(lines)
        parts, tags = fast.preserve(lines)
        assert pieces == parts
        assert [(m.index, m.position, m.mark) for m in marks] == tags
        spoken = [part + ' ' for part in parts]
        assert fast.restore(spoken[:], tags, default_separator, False) == original.restore(
            spoken[:], marks, default_separator, False)
    from kokoro_onnx.tokenizer import Tokenizer
    engine = Tokenizer()
    fast = ReusableTokenizer(engine, diagnostics=True)
    assert fast.phonemize("One, two.") == engine.phonemize("One, two.")
    assert fast.backend._words_mismatch._count_txt
