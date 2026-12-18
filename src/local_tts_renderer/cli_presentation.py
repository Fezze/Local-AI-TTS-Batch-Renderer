from __future__ import annotations

from pathlib import Path

from .document_helpers import sanitize_filename_component, slugify, build_output_layout
from .sources.model import SourceChapter, SourceNavigationNode

Chapter = SourceChapter
TocNode = SourceNavigationNode


def summarize_chapters(chapters: list[Chapter]) -> list[dict]:
    summary: list[dict] = []
    for index, chapter in enumerate(chapters, start=1):
        words = chapter.text.split()
        summary.append(
            {
                "index": index,
                "title": chapter.title,
                "group": chapter.group,
                "chars": len(chapter.text),
                "words": len(words),
                "preview": " ".join(words[:20]),
            }
        )
    return summary


def print_chapter_summary(source_path: Path, chapters: list[Chapter]) -> None:
    print(f"Source: {source_path}")
    for item in summarize_chapters(chapters):
        group = f" [{item['group']}]" if item["group"] else ""
        print(
            f"{item['index']:3d}. {item['title']}{group}\n"
            f"     chars={item['chars']} words={item['words']} preview={item['preview']}"
        )


def print_toc_tree(nodes: list[TocNode], depth: int = 0) -> None:
    for node in nodes:
        indent = "  " * depth
        href = f" -> {node.href}" if node.href else ""
        print(f"{indent}- {node.title}{href}")
        if node.children:
            print_toc_tree(node.children, depth + 1)


def print_output_structure_preview(source_path: Path, chapters: list[Chapter], navigation=None, output_dir=None) -> None:
    directories, positions = build_output_layout(chapters, navigation or [])
    root = Path(output_dir or "out") / slugify(source_path.stem)
    print(f"{root.as_posix()}/")
    for index, chapter in enumerate(chapters, 1):
        group = directories[chapter.group] if chapter.group else Path()
        stem = f"{positions[index]:02d}-{sanitize_filename_component(chapter.title)}"
        print(f"  {index:3d}. {(group / stem).as_posix()}")


__all__ = [
    "print_chapter_summary",
    "print_output_structure_preview",
    "print_toc_tree",
    "summarize_chapters",
]
