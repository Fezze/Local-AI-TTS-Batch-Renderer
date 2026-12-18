from __future__ import annotations

from bisect import bisect_right
from dataclasses import replace
import re

from .part_naming import numbered_part_stem
from .scheduler_types import ChapterJob
from .sources.model import SourceChapter

DEFAULT_JOB_MAX_CHARS = None
_LAST_WORD = re.compile(r"(\w+)\Z")
_CONTENT = re.compile(r"\S")


def text_boundaries(text: str) -> tuple[list[int], list[int]]:
    """Return paragraph and conservative sentence endings, preserving whitespace."""
    paragraphs = [match.end() for match in re.finditer(r'\n\s*\n', text)]
    # Preserve punctuation and whitespace in the preceding slice. Conservative
    # sentence starts avoid interpreting decimals and most abbreviations as ends.
    abbreviations = {'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'vs', 'etc', 'fig', 'no', 'vol', 'np', 'tj', 'tzn'}
    sentences = []
    for match in re.finditer(r'''[.!?…]["'”’»)]*\s+(?=[A-ZÀ-ÖØ-ÞĄĆĘŁŃÓŚŹŻ0-9“"'‘«])''', text):
        if text[match.start()] == '.':
            token = _LAST_WORD.search(text, max(0, match.start() - 64), match.start())
            if token and (len(token[0]) == 1 or token[0].lower() in abbreviations):
                continue
        sentences.append(match.end())
    return paragraphs, sentences


def natural_text_ranges(text: str, target: int) -> list[tuple[int, int]]:
    """Partition exactly, preferring paragraphs; never cut inside a sentence."""
    if target <= 0 or len(text) <= target:
        return [(0, len(text))]
    paragraphs, sentences = text_boundaries(text)
    last_content = len(text.rstrip())
    ranges = []
    start = 0
    while start < len(text):
        limit = start + target
        end = len(text)
        if limit < len(text) and start < last_content:
            first = _CONTENT.search(text, start).start()
            for ends in (paragraphs, sentences):
                index = bisect_right(ends, limit)
                if index and ends[index - 1] > first:
                    end = ends[index - 1]
                    break
            else:
                # A long sentence may exceed the requested size.
                for ends in (paragraphs, sentences):
                    index = bisect_right(ends, first)
                    if index < len(ends):
                        end = min(end, ends[index])
        if end >= last_content:
            end = len(text)
        ranges.append((start, end))
        start = end
    return ranges


def select_chapter_text(chapter: SourceChapter, start: int = 0, end: int | None = None) -> SourceChapter:
    end = len(chapter.text) if end is None else end
    if not 0 <= start < end <= len(chapter.text):
        raise ValueError('Invalid chapter text range; regenerate the batch plan for this source.')
    return replace(chapter, text=chapter.text[start:end])


def split_chapter_job(job: ChapterJob, chapter: SourceChapter, target: int,
                      chunk_chars: int, *, ranges: list[tuple[int, int]] | None = None) -> list[ChapterJob]:
    if ranges is None:
        ranges = natural_text_ranges(chapter.text, target)
    if len(ranges) > 1 and chapter.text[:ranges[0][1]].strip() == chapter.title.strip():
        ranges = [(0, ranges[1][1]), *ranges[2:]]
    if len(ranges) == 1:
        return [job]
    # Keep existing segmented audio names stable for resumed batches.
    segment_stem = job.output_name.replace(".", "-")
    return [replace(
        job,
        output_name=numbered_part_stem(segment_stem, index),
        text_start=start, text_end=end, segment_index=index, segment_count=len(ranges),
        estimated_chars=end-start,
        estimated_chunks=max(1, (end-start+chunk_chars-1)//chunk_chars),
    ) for index, (start, end) in enumerate(ranges, 1)]
