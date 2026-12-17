from __future__ import annotations

import html
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .sources.model import SourceChapter, SourceNavigationNode

GROUP_PATH_SEPARATOR = " / "


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip()).strip("-").lower()
    return slug or "document"


def sanitize_filename_component(value: str) -> str:
    value = html.unescape(value).replace("\r\n", "\n")
    value = re.sub(r"\s+", " ", value.replace("\n", " ")).strip()
    value = value.replace(":", " -")
    value = re.sub(r'[<>:"/\\\\|?*]', "-", value)
    value = re.sub(r"\s*-\s*", " - ", value)
    value = re.sub(r"\s+", " ", value).strip(" .-")
    return value or "Document"


def clean_plain_text(text: str) -> str:
    text = html.unescape(text)
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def join_group_path(parts: list[str]) -> str | None:
    cleaned = [part.strip() for part in parts if part and part.strip()]
    return GROUP_PATH_SEPARATOR.join(cleaned) if cleaned else None


def split_group_path(group: str | None) -> list[str]:
    if not group:
        return []
    return [part.strip() for part in group.split(GROUP_PATH_SEPARATOR) if part.strip()]


def get_group_leaf_title(group: str | None) -> str:
    if not group:
        return "Chapter"
    return split_group_path(group)[-1]


def build_chapter_number_map(chapters: list[SourceChapter]) -> dict[int, int]:
    counters: dict[str | None, int] = {}
    mapping: dict[int, int] = {}
    for index, chapter in enumerate(chapters, start=1):
        key = chapter.group
        counters[key] = counters.get(key, 0) + 1
        mapping[index] = counters[key]
    return mapping


def build_group_directory_map(chapters: list[SourceChapter]) -> dict[str, Path]:
    counters_by_parent: dict[str, dict[str, int]] = {}
    mapping: dict[str, Path] = {}
    for chapter in chapters:
        if not chapter.group or chapter.group in mapping:
            continue
        raw_parts = split_group_path(chapter.group)
        parent_parts: list[str] = []
        numbered_parts: list[str] = []
        for raw_part in raw_parts:
            parent_key = join_group_path(parent_parts) or ""
            sibling_map = counters_by_parent.setdefault(parent_key, {})
            if raw_part not in sibling_map:
                sibling_map[raw_part] = len(sibling_map) + 1
            numbered_parts.append(f"{sibling_map[raw_part]:02d}-{slugify(raw_part)}")
            parent_parts.append(raw_part)
        mapping[chapter.group] = Path(*numbered_parts)
    return mapping


def _navigation_paths(
    nodes: list[SourceNavigationNode],
    selected_groups: set[str],
) -> dict[str, tuple[tuple[int, str], ...]]:
    paths = {}

    def walk(level: list[SourceNavigationNode], parent: tuple[tuple[int, str], ...]) -> None:
        for index, node in enumerate(level, start=1):
            current = (*parent, (index, node.title))
            group = join_group_path([title for _, title in current])
            if group in selected_groups:
                paths[group] = current if node.children else parent
            if node.children:
                walk(node.children, current)

    walk(nodes, ())
    return paths


def build_group_directory_map_from_navigation(
    nodes: list[SourceNavigationNode],
    selected_groups: set[str],
) -> dict[str, Path]:
    return {
        group: Path(*(f"{index:02d}-{sanitize_filename_component(title)}" for index, title in parts))
        for group, parts in _navigation_paths(nodes, selected_groups).items()
    }


def build_output_layout(
    chapters: list[SourceChapter], navigation: list[SourceNavigationNode],
) -> tuple[dict[str, Path], dict[int, int]]:
    """Number files and sibling folders by first appearance in reading order."""
    if not navigation:
        return build_group_directory_map(chapters), build_chapter_number_map(chapters)

    paths = _navigation_paths(navigation, {c.group for c in chapters if c.group})
    folders: dict[tuple[Path, str], Path] = {}
    directories: dict[str, Path] = {}
    numbers: dict[int, int] = {}
    counters: dict[Path, int] = {}

    def next_number(parent: Path) -> int:
        counters[parent] = counters.get(parent, 0) + 1
        return counters[parent]

    for index, chapter in enumerate(chapters, start=1):
        directory = Path()
        if chapter.group:
            for _, title in paths.get(chapter.group, ((0, chapter.group),)):
                key = (directory, title)
                if key not in folders:
                    folders[key] = directory / f"{next_number(directory):02d}-{sanitize_filename_component(title)}"
                directory = folders[key]
            directories[chapter.group] = directory
        numbers[index] = next_number(directory)
    return directories, numbers


__all__ = [
    "GROUP_PATH_SEPARATOR",
    "build_chapter_number_map",
    "build_output_layout",
    "build_group_directory_map",
    "build_group_directory_map_from_navigation",
    "clean_plain_text",
    "get_group_leaf_title",
    "join_group_path",
    "sanitize_filename_component",
    "slugify",
    "split_group_path",
]
