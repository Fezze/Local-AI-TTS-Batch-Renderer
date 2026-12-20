from __future__ import annotations

import json
from pathlib import Path

from functools import lru_cache
import numpy as np
import soundfile as sf

from .cli_audio_utils import (
    build_mp3_encoder,
    build_temp_part_base_name,
    compute_part_output_paths,
    cross_process_io_gate,
    extract_track_number,
    safe_remove_path,
    write_mp3_tags,
)
from .atomic_io import write_json_atomic
from .audio_integrity import digest_file, validate_samples
from .cli_models import AudioMetadata
from .document_helpers import get_group_leaf_title, sanitize_filename_component


class OutputPartWriter:
    def __init__(
        self,
        output_root: Path,
        base_output_dir: Path,
        part_index: int,
        multi_part: bool,
        sample_rate: int,
        force: bool,
        group_name: str | None = None,
        audio_metadata: AudioMetadata | None = None,
        mp3_only: bool = False,
        final_stem_override: str | None = None,
        inventory: Path | None = None,
    ):
        self.part_index = part_index
        self.sample_rate = sample_rate
        self.group_name = group_name
        self.output_root = output_root
        self.base_output_dir = base_output_dir
        self.io_gate_lock_path = self.base_output_dir / ".local_tts_io.lock"
        self.multi_part = multi_part
        self.audio_metadata = audio_metadata
        self.mp3_only = mp3_only
        self.force = force
        self.final_stem_override = final_stem_override
        self.base_name = build_temp_part_base_name(part_index=part_index, final_stem_override=final_stem_override)
        self.wav_path, self.mp3_path = compute_part_output_paths(
            output_root,
            base_output_dir,
            part_index,
            multi_part,
            self.base_name,
            group_name,
            final_stem_override,
        )

        self.chapter_titles: list[str] = []
        self.inventory = inventory
        for path in (self.wav_path, self.mp3_path):
            if path.is_symlink() or path.resolve() != base_output_dir.resolve() / path.relative_to(base_output_dir):
                raise ValueError(f"Unsafe audio path: {path}")
        if not force and (self.wav_path.exists() or self.mp3_path.exists()):
            raise FileExistsError(f"Output already exists for {self.wav_path.stem}. Use --force to overwrite.")

        self._record_pending((self.wav_path, self.mp3_path))
        if not self.mp3_only:
            self.wav_path.parent.mkdir(parents=True, exist_ok=True)
        self.mp3_path.parent.mkdir(parents=True, exist_ok=True)
        self.wav_file = None if self.mp3_only else sf.SoundFile(
            str(self.wav_path),
            mode="w" if force else "x",
            samplerate=sample_rate,
            channels=1,
            subtype="PCM_16",
        )
        self.encoder = build_mp3_encoder(sample_rate=sample_rate, bitrate_kbps=192, channels=1)
        self.mp3_handle = self.mp3_path.open("wb" if force else "xb")
        self.closed = False
        self.start_chunk: int | None = None
        self.end_chunk: int | None = None
        self.samples_written = 0
        print(
            json.dumps(
                {
                    "part_open": True,
                    "part": self.part_index,
                    "group": self.group_name,
                    "mp3_path": str(self.mp3_path.absolute()),
                }
            ),
            flush=True,
        )

    def _record_pending(self, *pairs):
        if self.inventory:
            write_json_atomic(self.inventory, {"pending": [
                {"part": self.part_index, "chapter_titles": self.chapter_titles,
                 "group": self.group_name, "mp3_path": str(mp3.absolute()),
                 "wav_path": None if self.mp3_only else str(wav.absolute())}
                for wav, mp3 in pairs
            ]})

    @staticmethod
    @lru_cache(maxsize=8)
    def _silence(count):
        silence = np.zeros(count, dtype=np.float32)
        silence.flags.writeable = False
        return silence

    def write_silence(self, count):
        if count < 0:
            raise ValueError("Negative silence length")
        while count:
            block = min(count, 65536)
            self._encode(self._silence(block))
            count -= block

    def write_audio(self, audio: np.ndarray) -> None:
        self._encode(validate_samples(audio, self.sample_rate))

    def _encode(self, mono_audio):
        if self.wav_file is not None:
            self.wav_file.write(mono_audio)
        size = len(mono_audio)
        if not hasattr(self, "_samples") or self._samples.size < size:
            capacity = max(size, min(1 << 20, 2 * getattr(self, "_capacity", 0)))
            self._samples, self._pcm = np.empty(capacity, dtype=np.float32), np.empty(capacity, dtype=np.int16)
            self._capacity = capacity
        samples, pcm = self._samples[:size], self._pcm[:size]
        np.clip(mono_audio, -1.0, 1.0, out=samples)
        np.multiply(samples, 32767.0, out=pcm, casting="unsafe")
        self.mp3_handle.write(self.encoder.encode(pcm.tobytes()))
        self.samples_written += len(mono_audio)
        if self._capacity > 1 << 20:
            del self._samples, self._pcm
            self._capacity = 0

    def close(self, force_numbered_first_part: bool = False) -> dict:
        self.mp3_handle.write(self.encoder.flush())
        self.mp3_handle.close()
        if self.wav_file is not None:
            self.wav_file.close()
        self.closed = True
        final_title = self.chapter_titles[0] if self.chapter_titles else get_group_leaf_title(self.group_name)
        final_base_name = sanitize_filename_component(self.final_stem_override or final_title)
        final_wav_path, final_mp3_path = compute_part_output_paths(
            self.output_root,
            self.base_output_dir,
            self.part_index,
            self.multi_part,
            final_base_name,
            self.group_name,
            self.final_stem_override,
            force_numbered_first_part=force_numbered_first_part,
        )
        if self.audio_metadata is not None:
            album = get_group_leaf_title(self.group_name) if self.group_name else self.audio_metadata.source_title
            track = extract_track_number(final_mp3_path.stem, self.part_index)
            write_mp3_tags(self.mp3_path, final_title, track, self.audio_metadata, album_title=album)
        with cross_process_io_gate(self.io_gate_lock_path):
            moves: list[tuple[Path, Path]] = []
            if not self.mp3_only and self.wav_path != final_wav_path:
                moves.append((self.wav_path, final_wav_path))
            if self.mp3_path != final_mp3_path:
                moves.append((self.mp3_path, final_mp3_path))
            collisions = [destination for _, destination in moves if destination.exists() or destination.is_symlink()]
            if collisions and not self.force:
                raise FileExistsError(
                    f"Output already exists: {collisions[0]}. Use --force to overwrite."
                )
            self._record_pending((self.wav_path, self.mp3_path), (final_wav_path, final_mp3_path))
            for source, destination in moves:
                if destination.exists():
                    if not safe_remove_path(destination) and destination.exists():
                        raise OSError(f"Could not replace existing output: {destination}")
                source.replace(destination)
            self.wav_path = final_wav_path
            self.mp3_path = final_mp3_path
        part_payload = {
            "part": self.part_index,
            "mp3_sha256": digest_file(self.mp3_path),
            "wav_sha256": None if self.mp3_only else digest_file(self.wav_path),
            "wav_path": None if self.mp3_only else str(self.wav_path.absolute()),
            "mp3_path": str(self.mp3_path.absolute()),
            "duration_seconds": self.samples_written / self.sample_rate,
            "group": self.group_name,
            "chapter_titles": self.chapter_titles,
            "start_chunk": self.start_chunk,
            "end_chunk": self.end_chunk,
        }
        print(
            json.dumps(
                {
                    "part_close": True,
                    "part": self.part_index,
                    "group": self.group_name,
                    "start_chunk": self.start_chunk,
                    "end_chunk": self.end_chunk,
                    "duration_seconds": part_payload["duration_seconds"],
                    "mp3_path": str(self.mp3_path.absolute()),
                }
            ),
            flush=True,
        )
        return part_payload

    def discard_incomplete(self):
        if not self.closed:
            self.abort()
            self.mp3_path.unlink(missing_ok=True)
            if self.wav_file is not None:
                self.wav_path.unlink(missing_ok=True)

    def abort(self) -> None:
        if self.closed:
            return
        if not self.mp3_handle.closed:
            self.mp3_handle.close()
        if self.wav_file is not None:
            self.wav_file.close()
        self.closed = True


__all__ = ["OutputPartWriter"]
