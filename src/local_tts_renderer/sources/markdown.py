from __future__ import annotations

import re
from pathlib import Path

from .model import SourceChapter, SourceDocument, SourceMetadata
from .registry_types import SourceLoadOptions


SUPPORTED_SUFFIXES = frozenset({".md", ".markdown"})
MAX_CHAPTER_HEADING_LEVEL = 4
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


def can_load(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_SUFFIXES


def _prose(text: str) -> str:
    lines = strip_front_matter(text).splitlines()
    result = []
    fence = None
    for line in lines:
        if fence:
            if re.fullmatch(r" {0,3}" + fence[0] + "{" + str(len(fence)) + r",}\s*", line):
                fence = None
            continue
        match = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if match:
            fence = match[1]
            result.append("")
        else:
            result.append(line)
    return "\n".join(result)


def clean_markdown(text: str) -> str:
    text = _prose(text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"<!--.*?-->|</?[a-zA-Z][\w:-]*(?:\s+[^<>]*)?/?>", " ", text)
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^>\s*", "", line)
        line = re.sub(r"^\s*[-*+]\s+", "", line)
        line = re.sub(r"^\s*\d{1,3}\.\s+", "", line)
        if re.fullmatch(r"[-|:\s]+", line):
            continue
        line = line.replace("|", " ")
        line = line.replace("*", "")
        line = line.replace("_", " ")
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_front_matter(text: str) -> str:
    text = text.lstrip("\ufeff").replace("\r\n", "\n")
    return re.sub(r"\A---[ \t]*\n.*?^(?:---|\.\.\.)[ \t]*(?:\n|\Z)", "", text,
                  count=1, flags=re.DOTALL | re.MULTILINE)


def _split_text_by_limit(text: str, max_length: int) -> list[str]:
    if max_length <= 0 or len(text) <= max_length:
        return [text]
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_length)
        if end < len(text):
            split_at = text.rfind("\n\n", start, end + 2)
            if split_at <= start:
                split_at = next((i for i in range(end, start, -1) if text[i].isspace()), end)
            end = split_at
        chunk = text[start:end].strip()
        if chunk:
            parts.append(chunk)
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
    return parts or [text]


def _resolve_chapter_heading_level(lines: list[str], requested_level: int) -> int:
    if requested_level < 0 or requested_level > MAX_CHAPTER_HEADING_LEVEL:
        raise ValueError(f"Markdown chapter heading level must be between 0 and {MAX_CHAPTER_HEADING_LEVEL}.")
    if requested_level > 0:
        return requested_level

    counts = {level: 0 for level in range(1, MAX_CHAPTER_HEADING_LEVEL + 1)}
    for line in lines:
        match = HEADING_RE.match(line.strip())
        if not match:
            continue
        level = len(match.group(1))
        if level <= MAX_CHAPTER_HEADING_LEVEL:
            counts[level] += 1

    for level in range(1, MAX_CHAPTER_HEADING_LEVEL + 1):
        if counts[level] > 1:
            return level
    return MAX_CHAPTER_HEADING_LEVEL


def split_markdown_chapters(
    text: str,
    fallback_title: str,
    *,
    single_chapter: bool = False,
    max_chapter_chars: int = 0,
    chapter_heading_level: int = 0,
) -> list[SourceChapter]:
    if single_chapter:
        cleaned = clean_markdown(text)
        if max_chapter_chars > 0 and len(cleaned) > max_chapter_chars:
            return [
                SourceChapter(title=fallback_title if index == 1 else f"{fallback_title} {index}", text=part)
                for index, part in enumerate(_split_text_by_limit(cleaned, max_chapter_chars), start=1)
            ]
        return [SourceChapter(title=fallback_title, text=cleaned)]
    lines = _prose(text).splitlines()
    selected_heading_level = _resolve_chapter_heading_level(lines, chapter_heading_level)
    chapters: list[SourceChapter] = []
    current_title: str | None = None
    current_lines: list[str] = []
    for line in lines:
        match = HEADING_RE.match(line.strip())
        if match and len(match.group(1)) <= selected_heading_level:
            if current_lines:
                chapter_text = clean_markdown("\n".join(current_lines))
                if chapter_text:
                    chapters.append(SourceChapter(title=current_title or fallback_title, text=chapter_text))
            current_title = match.group(2).strip()
            current_lines = []
            continue
        current_lines.append(line)
    if current_lines:
        chapter_text = clean_markdown("\n".join(current_lines))
        if chapter_text:
            chapters.append(SourceChapter(title=current_title or fallback_title, text=chapter_text))
    if max_chapter_chars > 0:
        split_chapters: list[SourceChapter] = []
        for chapter in chapters or [SourceChapter(title=fallback_title, text=clean_markdown(text))]:
            pieces = _split_text_by_limit(chapter.text, max_chapter_chars)
            if len(pieces) == 1:
                split_chapters.append(chapter)
                continue
            for index, piece in enumerate(pieces, start=1):
                split_chapters.append(SourceChapter(title=f"{chapter.title} {index}", text=piece))
        return split_chapters
    return chapters or [SourceChapter(title=fallback_title, text=clean_markdown(text))]


def load(path: Path, options: SourceLoadOptions | None = None) -> SourceDocument:
    options = options or SourceLoadOptions()
    raw_text = path.read_text(encoding="utf-8-sig")
    chapters = split_markdown_chapters(
        raw_text,
        fallback_title=path.stem,
        single_chapter=options.markdown.single_chapter,
        max_chapter_chars=options.markdown.max_chapter_chars,
        chapter_heading_level=options.markdown.chapter_heading_level,
    )
    return SourceDocument(
        path=path,
        metadata=SourceMetadata(source_title=path.stem),
        chapters=chapters,
    )


__all__ = ["SUPPORTED_SUFFIXES", "can_load", "clean_markdown", "load", "split_markdown_chapters", "strip_front_matter"]
