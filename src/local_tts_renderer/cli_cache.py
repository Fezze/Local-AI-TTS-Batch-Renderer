from __future__ import annotations

import json
from pathlib import Path

from .sources.model import SourceChapter as Chapter
from .worker_snapshot import _digest


def load_chapters_from_cache(cache_path: Path) -> list[Chapter]:
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if payload.get("version") != 1 or _digest(payload) != cache_path.stem:
            raise ValueError("Invalid document snapshot identity")
        payload = payload.get("document", {})
        payload = payload.get("chapters") if isinstance(payload, dict) else None
    return parse_chapters(payload)


def parse_chapters(payload) -> list[Chapter]:
    if not isinstance(payload, list) or not payload:
        raise ValueError("Expected a nonempty list of chapters")
    chapters = []
    for index, item in enumerate(payload, 1):
        if (not isinstance(item, dict)
                or not all(isinstance(item.get(key), str) and item[key].strip() for key in ("title", "text"))
                or (item.get("group") is not None and not isinstance(item["group"], str))):
            raise ValueError(f"Invalid chapter cache entry at index {index}")
        chapters.append(Chapter(title=item["title"], text=item["text"], group=item.get("group")))
    return chapters


__all__ = ["load_chapters_from_cache"]
