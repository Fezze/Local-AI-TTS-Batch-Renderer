from __future__ import annotations

import ast
from pathlib import Path

from local_tts_renderer import chunking, cli_core, cli_entry, render, scheduler
from local_tts_renderer.sources.model import SourceChapter, SourceDocument, SourceMetadata, SourceNavigationNode


SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "local_tts_renderer"


def _read_module(relative_path: str) -> str:
    return (SRC_ROOT / relative_path).read_text(encoding="utf-8-sig")


def test_internal_modules_do_not_use_input_parsers_facade() -> None:
    offenders: list[str] = []
    for path in SRC_ROOT.rglob("*.py"):
        if path == SRC_ROOT / "input_parsers.py":
            continue
        text = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(text)
        names = [alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                 for alias in node.names]
        names.extend(node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom))
        if any("input_parsers" in name.split(".") for name in names):
            offenders.append(str(path.relative_to(SRC_ROOT)))
    assert offenders == []


def test_orchestration_uses_source_layer_without_legacy_escape_hatches() -> None:
    for module in ("cli_entry.py", "scheduler_scan.py"):
        text = _read_module(module)
        tree = ast.parse(text)
        assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                   and node.func.id == "load_source" for node in ast.walk(tree))
        assert "_ORIGINAL_LOAD_CHAPTERS" not in text
        assert "load_chapters is not" not in text
        for comparison in (node for node in ast.walk(tree) if isinstance(node, ast.Compare)):
            if any(isinstance(node, ast.Attribute) and node.attr == "suffix" for node in ast.walk(comparison)):
                assert not any(isinstance(node, ast.Constant) and node.value in (".epub", ".md")
                               for node in ast.walk(comparison))


def test_cli_core_stays_minimal() -> None:
    assert sorted(cli_core.__all__) == ["main", "parse_args"]
    assert not any(isinstance(node, (ast.FunctionDef, ast.ClassDef))
                   for node in ast.parse(_read_module("cli_core.py")).body)
    assert all(callable(getattr(cli_core, name)) for name in cli_core.__all__)


def test_public_compatibility_shims_stay_small() -> None:
    assert render.__all__ == ["render_audio", "write_mp3_from_audio", "write_mp3_from_wav"]
    assert chunking.__all__ == [
        "build_chunks",
        "chunk_section",
        "split_paragraphs",
        "split_sentences",
        "split_text_for_retry",
    ]
    assert scheduler.__all__ == [
        "ChapterJob",
        "WorkerConfig",
        "WorkerStatus",
        "build_worker_command",
        "choose_worker_max_chars",
        "cpu_allowed_chunk_budget",
        "main",
        "parse_args",
        "resolve_worker_silence_timeout",
        "select_next_job",
        "update_worker_phase",
    ]


def test_cached_chapters_keep_document_metadata_and_navigation_context() -> None:
    cached_chapters = [SourceChapter(title="Cached", text="cached text", group="Book / Part")]
    document = SourceDocument(
        path=Path("book.epub"),
        metadata=SourceMetadata(source_title="Real Metadata", author="Author"),
        chapters=cached_chapters,
        navigation=[
            SourceNavigationNode(
                title="Book",
                children=[SourceNavigationNode(title="Part")],
            )
        ],
    )

    metadata = cli_entry._audio_metadata_from_source(document)
    group_map = cli_entry._group_directory_map_for_source(document)

    assert metadata.source_title == "Real Metadata"
    assert metadata.author == "Author"
    assert group_map["Book / Part"] == Path("01-Book")


def test_python_files_stay_within_line_limit() -> None:
    root = SRC_ROOT.parents[1]
    paths = [*root.glob("*.py"), *SRC_ROOT.rglob("*.py"),
             *(root / "scripts").rglob("*.py"), *(root / "tests").rglob("*.py")]
    oversized = [str(path.relative_to(root)) for path in paths
                 if len(path.read_text(encoding="utf-8-sig").splitlines()) > 500]
    assert oversized == []
