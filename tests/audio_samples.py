"""Decodable audio for legacy manifests without checksums."""
import numpy as np
from local_tts_renderer.cli_audio_utils import write_mp3_from_audio


def write_sample_mp3(path):
    write_mp3_from_audio(np.zeros(24000, dtype=np.float32), 24000, path, 128, False)
