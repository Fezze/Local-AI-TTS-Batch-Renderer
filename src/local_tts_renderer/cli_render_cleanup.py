from __future__ import annotations

import json
import re
from pathlib import Path
from collections.abc import Iterable, Sequence

from .audio_integrity import valid_audio
from .artifact_paths import _artifact_roots, _owned_stem, owned_path
from .part_naming import manifest_path_for, checkpoint_path_for
from .cli_audio_utils import build_temp_part_base_name, compute_part_output_paths
from .cli_resume import ResumeCheckpointError, remove_exact_artifacts
from .document_helpers import sanitize_filename_component


def read_untrusted_resume_state(checkpoint_path: Path) -> dict | None:
    if not checkpoint_path.exists():
        return None
    try:
        value = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def pending_part_paths(
    *,
    output_root: Path,
    base_output_dir: Path,
    part_index: int,
    multi_part: bool,
    group_name: str | None,
    final_stem_override: str | None,
) -> tuple[Path, Path]:
    base_name = build_temp_part_base_name(
        part_index=part_index,
        final_stem_override=final_stem_override,
    )
    return compute_part_output_paths(
        output_root,
        base_output_dir,
        part_index,
        multi_part,
        base_name,
        group_name,
        final_stem_override,
    )


def pending_inventory(root):
    return root.with_name(root.name + ".pending.json")


def _document_files(base, root):
    for record, key in ((manifest_path_for(root), "parts"), (checkpoint_path_for(root), "output_parts"),
                        (pending_inventory(root), "pending")):
        items = (read_untrusted_resume_state(record) or {}).get(key)
        if not isinstance(items, list):
            continue
        for part in items:
            if not isinstance(part, dict) or type(part.get("part")) is not int:
                continue
            number = part["part"]
            titles = part.get("chapter_titles")
            names = {f"{number:02d}-_part-{number:02d}", f"_part-{number:02d}"}
            if number == 1:
                names.add(root.name)
            if isinstance(titles, list) and titles and isinstance(titles[0], str):
                title = sanitize_filename_component(titles[0])
                names.add(f"{number:02d}-{title}")
                if number == 1 and part.get("group"):
                    names.add(title)
            for kind in ("mp3", "wav"):
                path = owned_path(base, root, None, kind, part.get(kind + "_path"))
                if path and path.stem in names and path.is_file():
                    yield path


def list_render_artifacts(
    *,
    base_output_dir: Path,
    output_root: Path,
    final_stem_override: str | None,
) -> tuple[Path, ...]:
    """List audio paths owned by one render job, based only on its output identity."""

    if final_stem_override is None:
        return tuple(dict.fromkeys(_document_files(base_output_dir, output_root)))
    owned: list[Path] = []
    for directory, suffix in zip(
        _artifact_roots(base_output_dir, output_root),
        (".wav", ".mp3"),
        strict=True,
    ):
        if not directory.exists():
            continue
        candidates = directory.iterdir()
        for path in candidates:
            if path.suffix.lower() != suffix or not (path.is_file() or path.is_symlink()):
                continue
            if _owned_stem(path.stem, final_stem_override):
                owned.append(path)
    return tuple(owned)


def load_complete_manifest(
    *,
    manifest_path: Path,
    base_output_dir: Path,
    output_root: Path,
    final_stem_override: str | None,
    expected_chapters: Sequence[tuple[str, str]],
    expected_settings: dict | None = None,
) -> dict | None:
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict):
        return None
    if expected_settings and any(value.get(key) != setting for key, setting in expected_settings.items()):
        return None
    parts = value.get("parts")
    chunks = value.get("chunks")
    if not isinstance(parts, list) or not parts or not isinstance(chunks, list) or not chunks:
        return None
    if value.get("chapter_count") != len(expected_chapters) or value.get("chunk_count") != len(chunks):
        return None
    expected = [(i, title, " ".join(text.split()))
                for i, (title, text) in enumerate(expected_chapters, 1) if text.strip()]
    runs = []
    for index, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict) or chunk.get("index") != index:
            return None
        chapter, text = chunk.get("chapter"), chunk.get("text")
        if not isinstance(text, str) or chunk.get("chars") != len(text) or not text.strip():
            return None
        chapter_id = chunk.get("chapter_index")
        if "chapter_index" in chunk and type(chapter_id) is not int:
            return None
        if not runs or runs[-1][:2] != (chapter_id, chapter):
            if chunk.get("continues_word"):
                return None
            runs.append((chapter_id, chapter, []))
        elif not chunk.get("continues_word"):
            runs[-1][2].append(" ")
        runs[-1][2].append(" ".join(text.split()))
    if len(runs) != len(expected):
        return None
    for (idx, title, pieces), (number, name, content) in zip(runs, expected):
        if idx not in (None, number) or title != name or "".join(pieces) != content:
            return None

    expected_start_chunk = 1
    counters = {}
    for part in parts:
        if not isinstance(part, dict):
            return None
        start_chunk = part.get("start_chunk")
        end_chunk = part.get("end_chunk")
        part_number = part.get("part")
        group = part.get("group")
        if (
            type(start_chunk) is not int
            or start_chunk != expected_start_chunk
            or type(end_chunk) is not int
            or end_chunk < start_chunk
            or type(part_number) is not int
            or part_number < 1
            or (group is not None and not isinstance(group, str))
        ):
            return None
        expected_part_number = counters.get(group, 0) + 1
        if part_number != expected_part_number:
            return None
        expected_start_chunk = end_chunk + 1
        counters[group] = part_number
    if expected_start_chunk != len(chunks) + 1:
        return None

    seen_artifacts: set[Path] = set()
    try:
        for part in parts:
            for kind in ("mp3", "wav"):
                raw = part.get(kind + "_path")
                if raw is None and kind == "wav" and value.get("mp3_only", True):
                    continue
                path = owned_path(base_output_dir, output_root, final_stem_override, kind, raw)
                if path is None or path in seen_artifacts or not valid_audio(path, kind, part):
                    return None
                seen_artifacts.add(path)
    except (OSError, ValueError, RuntimeError):
        return None
    if value.get("keep_chunks"):
        stem = output_root / final_stem_override if final_stem_override else output_root
        directory = stem.with_name(stem.name + "-chunks")
        if directory.is_symlink() or any(not (directory / f"{i:04d}.wav").is_file()
                                         for i in range(1, len(chunks) + 1)):
            return None
    return value


def remove_uncommitted_render_artifacts(
    *,
    base_output_dir: Path,
    output_root: Path,
    final_stem_override: str | None,
    committed_files: Iterable[Path | str],
) -> tuple[Path, ...]:
    committed: set[Path] = set()
    for value in committed_files:
        path = Path(value)
        candidate = path if path.is_absolute() else base_output_dir / path
        committed.add(candidate.resolve(strict=False))
    owned = list_render_artifacts(
        base_output_dir=base_output_dir,
        output_root=output_root,
        final_stem_override=final_stem_override,
    )
    owned_resolved = {path.resolve(strict=False) for path in owned}
    if not committed.issubset(owned_resolved):
        raise ResumeCheckpointError(
            "Checkpoint contains an output path that is not owned by this render job. "
            "Run again with --fresh to discard it safely."
        )
    uncommitted = [
        path
        for path in owned
        if path.resolve(strict=False) not in committed
    ]
    return remove_exact_artifacts(files=uncommitted, allowed_root=base_output_dir)


def reset_render_artifacts(
    *,
    base_output_dir: Path,
    output_root: Path,
    manifest_path: Path,
    checkpoint_path: Path,
    chunk_dir: Path,
    final_stem_override: str | None,
    include_manifest: bool,
) -> tuple[Path, ...]:
    """Remove artifacts owned by exactly one render job before a fresh run."""

    files: list[Path] = [checkpoint_path]
    if include_manifest:
        files.append(manifest_path)

    files.extend(list_render_artifacts(base_output_dir=base_output_dir, output_root=output_root,
                                       final_stem_override=final_stem_override))
    if not final_stem_override:
        files.append(pending_inventory(output_root))
    if chunk_dir.is_dir() and not chunk_dir.is_symlink():
        files.extend(p for p in chunk_dir.iterdir() if re.fullmatch(r"\d{4,}\.wav", p.name) and p.is_file())
    removed = remove_exact_artifacts(files=files, allowed_root=base_output_dir)
    if chunk_dir.is_dir() and not chunk_dir.is_symlink() and not any(chunk_dir.iterdir()):
        chunk_dir.rmdir()
    return removed


def prepare_render_artifacts(
    *,
    base_output_dir: Path,
    output_root: Path,
    manifest_path: Path,
    checkpoint_path: Path,
    chunk_dir: Path,
    final_stem_override: str | None,
    expected_chapters: Sequence[tuple[str, str]],
    force: bool,
    fresh: bool,
) -> None:
    """Resolve completed, resumable, and abandoned output before rendering."""

    completed_manifest = (
        load_complete_manifest(
            manifest_path=manifest_path,
            base_output_dir=base_output_dir,
            output_root=output_root,
            final_stem_override=final_stem_override,
            expected_chapters=expected_chapters,
        )
        if manifest_path.exists()
        else None
    )
    if completed_manifest is not None:
        if not force:
            raise FileExistsError(f"Output already exists for {output_root.name}. Use --force to overwrite.")
        include_manifest = True
    elif manifest_path.exists():
        if checkpoint_path.exists() and not fresh:
            return
        if not (fresh or force):
            raise FileExistsError(
                f"Incomplete output manifest exists for {output_root.name}. "
                "Use --fresh to discard it or --force to replace it."
            )
        include_manifest = True
    elif fresh or (force and not checkpoint_path.exists()):
        include_manifest = False
    else:
        return

    reset_render_artifacts(
        base_output_dir=base_output_dir,
        output_root=output_root,
        manifest_path=manifest_path,
        checkpoint_path=checkpoint_path,
        chunk_dir=chunk_dir,
        final_stem_override=final_stem_override,
        include_manifest=include_manifest,
    )


__all__ = [
    "list_render_artifacts",
    "load_complete_manifest",
    "pending_part_paths",
    "prepare_render_artifacts",
    "read_untrusted_resume_state",
    "remove_uncommitted_render_artifacts",
    "reset_render_artifacts",
]
