"""Shared ownership checks for manifest, checkpoint and cleanup paths."""
from pathlib import Path
import re

from .document_helpers import sanitize_filename_component
from .part_naming import split_numbered_title


def _owned_stem(stem: str, final_stem_override: str) -> bool:
    normalized = sanitize_filename_component(final_stem_override)
    if stem in {final_stem_override, normalized}:
        return True
    # The writer preserves spaced hyphens in the first part and uses compact
    # hyphens in subsequent numbered parts. Accept exactly those two forms.
    for variant in (normalized, re.sub(r"\s*-\s*", "-", normalized).strip()):
        chapter_match = split_numbered_title(variant)
        if chapter_match:
            chapter_number, title = chapter_match
            if re.fullmatch(rf"{re.escape(chapter_number)}-\d+ - {re.escape(title.strip())}", stem):
                return True
        elif re.fullmatch(rf"\d+-{re.escape(variant)}", stem):
            return True
    return bool(re.fullmatch(rf"\d+-tmp-{re.escape(normalized)}-part-\d+", stem))


def _artifact_roots(
    base_output_dir: Path,
    output_root: Path,
) -> tuple[Path, Path]:
    relative_root = output_root.relative_to(base_output_dir)
    return (
        base_output_dir / "wav" / relative_root,
        base_output_dir / "mp3" / relative_root,
    )


def owned_path(base: Path, root: Path, stem: str | None, kind: str, raw) -> Path | None:
    if not isinstance(raw, str) or not raw or kind not in ("wav", "mp3"):
        return None
    directory = base / kind / root.relative_to(base)
    path = base / raw
    if path.suffix.lower() != "." + kind or not path.is_relative_to(directory) or ".." in path.parts:
        return None
    if stem and (path.parent != directory or not _owned_stem(path.stem, stem)):
        return None
    if path.resolve() != base.resolve() / path.relative_to(base):
        return None
    return path
