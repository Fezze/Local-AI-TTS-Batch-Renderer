from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .cli_render_cleanup import load_complete_manifest
from .part_naming import manifest_path_for
from .document_helpers import slugify
from .scheduler_types import ChapterJob
from .sources import SourceChapter


class CompletionCache(dict):
    """Scope the index and manifest decisions to a single immutable document and configuration."""
    def __init__(self, chapters, settings):
        super().__init__()
        self.settings = settings
        self.document = []
        self.groups = {}
        for chapter in chapters:
            item = chapter.title, chapter.text
            self.document.append(item)
            self.groups.setdefault(chapter.group, []).append(item)


def is_job_complete(
    output_dir: Path,
    job: ChapterJob,
    expected_chapter: SourceChapter,
    expected_document_chapters: Sequence[SourceChapter],
    completion_cache: CompletionCache | None = None,
) -> bool:
    primary_output_root = output_dir / job.output_subdir
    source_output_root = output_dir / slugify(job.source_path.stem)
    indexed = isinstance(completion_cache, CompletionCache)
    if indexed:
        document = completion_cache.document
        group = completion_cache.groups.get(expected_chapter.group, [])
    else:
        document = tuple((c.title, c.text) for c in expected_document_chapters)
        group = tuple((c.title, c.text) for c in expected_document_chapters if c.group == expected_chapter.group)
    single = ((expected_chapter.title, expected_chapter.text),)
    candidates = [(manifest_path_for(primary_output_root / job.output_name), primary_output_root, job.output_name, single)]
    if primary_output_root != source_output_root:
        candidates.append((manifest_path_for(primary_output_root), primary_output_root, None, group))
    candidates.append((manifest_path_for(source_output_root), source_output_root, None, document))
    for manifest_path, output_root, final_stem_override, chapters in candidates:
        key = (manifest_path, id(chapters) if indexed and not final_stem_override else chapters)
        if completion_cache is not None and key in completion_cache:
            if completion_cache[key]:
                return True
            continue
        complete = False
        if manifest_path.exists():
            try:
                complete = load_complete_manifest(
                    manifest_path=manifest_path,
                    base_output_dir=output_dir,
                    output_root=output_root,
                    final_stem_override=final_stem_override,
                    expected_chapters=chapters,
                    expected_settings=completion_cache.settings if indexed else None,
                ) is not None
            except OSError:
                pass
        if completion_cache is not None:
            completion_cache[key] = complete
        if complete:
            return True
    return False


__all__ = ["CompletionCache", "is_job_complete"]