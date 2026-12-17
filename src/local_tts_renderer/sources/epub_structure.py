from __future__ import annotations

import re
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace

from ..document_helpers import clean_plain_text, join_group_path
from .model import SourceChapter


@dataclass(frozen=True)
class _Heading:
    start: int
    end: int
    title: str | None
    explicit: bool


class ChapterCollector:
    """Collect logical sections in spine order, across resource boundaries."""

    def __init__(self, fallback_title: str):
        self.fallback_title = fallback_title
        self.chapters: list[SourceChapter] = []
        self.pending: tuple[str, str | None] | None = None

    def add_document(self, body: ET.Element, path: str, toc: dict[str, tuple[list[str], bool]]) -> None:
        text, anchors, headings = _text_positions(body)
        boundaries: dict[int, tuple[str, str | None]] = {}
        fragment_boundaries = False
        for href, (titles, has_children) in toc.items():
            resource, _, fragment = href.partition('#')
            if resource != path:
                continue
            if fragment and fragment not in anchors:
                warnings.warn(f'EPUB TOC target not found: {href}', RuntimeWarning)
                continue
            position = anchors[fragment] if fragment else 0
            boundaries[position] = (titles[-1], join_group_path(titles if has_children else titles[:-1]))
            fragment_boundaries |= bool(fragment)
        # Multiple exact TOC targets define navigation. A lone entry point must
        # not hide chapter headings further inside the same resource.
        infer_headings = not fragment_boundaries or len(boundaries) == 1
        whitespace = re.compile(r"\s*")
        toc_starts = {whitespace.match(text, offset).end() for offset in boundaries}
        previous_heading_end = 0
        for heading in headings:
            if not infer_headings and not heading.explicit:
                continue
            # A semantic chapter starts a new section even immediately after a
            # part title. Keep the TOC label when it already marks that start.
            if whitespace.match(text, heading.start).end() not in toc_starts:
                if heading.explicit or not boundaries or text[previous_heading_end:heading.start].strip():
                    boundaries.setdefault(heading.start, (heading.title or self.fallback_title, None))
            previous_heading_end = max(previous_heading_end, heading.end)
        positions = sorted(boundaries)
        cursor = 0
        current = self.pending
        for position in [*positions, len(text)]:
            payload = clean_plain_text(text[cursor:position])
            if payload:
                if current is not None:
                    self.chapters.append(SourceChapter(current[0], payload, current[1]))
                    current = None
                elif self.chapters:
                    previous = self.chapters[-1]
                    self.chapters[-1] = replace(previous, text=previous.text + '\n\n' + payload)
                else:
                    self.chapters.append(SourceChapter(self.fallback_title, payload))
            if position in boundaries:
                current = boundaries[position]
            cursor = position
        self.pending = current


def _text_positions(body: ET.Element) -> tuple[str, dict[str, int], list[_Heading]]:
    pieces: list[str] = []
    anchors: dict[str, int] = {}
    headings: list[_Heading] = []
    position = 0

    def append(value: str | None) -> None:
        nonlocal position
        if value is not None:
            pieces.append(value)
            position += len(value)

    def walk(element: ET.Element) -> None:
        tag = element.tag.rsplit('}', 1)[-1]
        if tag in {'script', 'style'}:
            return
        block = tag in {'p', 'div', 'section', 'article', 'li', 'blockquote', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}
        if block:
            append('\n\n')
        if tag == 'br':
            append('\n')
        identifier = element.get('id') or element.get('{http://www.w3.org/XML/1998/namespace}id')
        if identifier:
            anchors.setdefault(identifier, position)
        if tag == 'a' and element.get('name'):
            anchors.setdefault(element.attrib['name'], position)
        heading_start = position
        is_heading = tag in {'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}
        semantic = element.get('{http://www.idpf.org/2007/ops}type', '').split()
        explicit = 'chapter' in semantic or element.get('role') == 'doc-chapter'
        if not is_heading and explicit:
            heading = next((child for child in element.iter() if child.tag.rsplit('}', 1)[-1] in {'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}), None)
            title = clean_plain_text(' '.join(heading.itertext())) if heading is not None else element.get('title')
            headings.append(_Heading(heading_start, heading_start, title, explicit=True))
        append(element.text)
        for child in element:
            walk(child)
            append(child.tail)
        if is_heading:
            title = clean_plain_text(' '.join(element.itertext()))
            if title:
                headings.append(_Heading(heading_start, position, title, explicit))
        if block:
            append('\n\n')

    walk(body)
    return ''.join(pieces), anchors, headings
