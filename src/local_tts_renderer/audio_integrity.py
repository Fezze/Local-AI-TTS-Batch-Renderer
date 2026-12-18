"""Validate published audio and retain digests for subsequent completion checks."""
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
from mutagen import MutagenError
from mutagen.mp3 import MP3


def digest_file(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def valid_audio(path: Path, kind: str, part: dict) -> bool:
    if path.suffix.lower() != '.' + kind or path.is_symlink():
        return False
    try:
        if not path.is_file() or not path.stat().st_size:
            return False
        expected = part.get(kind + '_sha256')
        if expected is not None:
            return digest_file(path) == expected
        # Older manifests lack checksums. Check the stream and the recorded length.
        if kind == 'mp3':
            info = MP3(path).info
            if info.sketchy or info.length <= 0:
                return False
        with sf.SoundFile(path) as audio:
            if audio.format not in (('MP3',) if kind == 'mp3' else ('WAV', 'WAVEX', 'RF64')):
                return False
            frames = 0
            for block in audio.blocks(blocksize=65536, dtype='float32'):
                if not np.isfinite(block).all():
                    return False
                frames += len(block)
            duration = part.get('duration_seconds')
            return frames > 0 and (duration is None or abs(frames / audio.samplerate - duration) < 0.25)
    except (MutagenError, OSError, RuntimeError, ValueError, TypeError, EOFError):
        return False


def validate_samples(samples, rate):
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0 or not np.isfinite(rate) or rate <= 0 or not np.isfinite(audio).all():
        raise ValueError("Synthesis returned invalid, non-finite or empty mono audio")
    return audio
