from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

from .cli_audio_utils import create_audio_with_retry, write_mp3_from_wav
from .worker_snapshot import SnapshotReader
from .render_guard import validate_output_names, validate_settings
from .execution_options import CPU
from .inference_session import ProviderFailure, create_engine, provider_error
from .work_planning import select_chapter_text
from .input_paths import expand_pattern, validate_source_outputs
from .cli_models import PartialRunComplete
from .cli_presentation import print_chapter_summary, print_output_structure_preview, print_toc_tree
from .cli_models import AudioMetadata
from .cli_render_flow import check_termination, render_audio, request_termination
from .cli_runtime import (
    configure_onnx_provider,
    configure_runtime_temp_dir,
    debug_trace,
    enable_windows_espeak_fallback,
    ensure_model_files,
    get_kokoro_class,
    get_onnxruntime,
    parse_args,
)
from .document_helpers import (
    build_group_directory_map,
    build_output_layout,
    sanitize_filename_component,
    slugify,
)
from .providers import runtime_providers, parse_provider_priority
from .sources import MarkdownIngestOptions, SourceDocument, SourceLoadOptions, load_source


def _interrupt_on_termination(_signum: int, _frame: object) -> None:
    request_termination()


def expand_inputs(paths: list[str]) -> list[Path]:
    expanded: list[Path] = []
    for item in paths:
        matches = expand_pattern(item)
        expanded.extend(matches)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in expanded:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _load_document_for_source(
    source_path: Path,
    md_single_chapter: bool,
    max_chapter_chars: int,
    md_chapter_heading_level: int,
) -> SourceDocument:
    return load_source(
        source_path,
        SourceLoadOptions(
            markdown=MarkdownIngestOptions(
                single_chapter=md_single_chapter,
                max_chapter_chars=max_chapter_chars,
                chapter_heading_level=md_chapter_heading_level,
            )
        ),
    )


def _audio_metadata_from_source(document: SourceDocument) -> AudioMetadata:
    metadata = document.metadata
    return AudioMetadata(
        source_title=metadata.source_title,
        author=metadata.author,
        publisher=metadata.publisher,
        published_date=metadata.published_date,
        language=metadata.language,
    )


def _group_directory_map_for_source(document: SourceDocument) -> dict[str, Path]:
    if not document.navigation:
        return build_group_directory_map(document.chapters)
    directories, _ = build_output_layout(document.chapters, document.navigation)
    return directories


def initialize_session(args, output_dir):
    if not args.voice.strip() or not 0.5 <= args.speed <= 2.0:
        raise ValueError("Expected a voice and speed between 0.5 and 2.0")
    initialized_at = time.monotonic()
    if len(getattr(args, "gpu_device_ids", (0,))) > 1:
        print(f"[run:device-selection] single render uses CUDA device {args.gpu_device_ids[0]}", flush=True)
    runtime_temp_dir = configure_runtime_temp_dir(output_dir=output_dir, temp_dir=args.temp_dir)
    enable_windows_espeak_fallback()
    model_dir = Path(args.model_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path, voices_path = ensure_model_files(model_dir)
    check_termination()
    model_identity = {
        "model": {"name": model_path.name, "size": model_path.stat().st_size},
        "voices": {"name": voices_path.name, "size": voices_path.stat().st_size},
    }
    provider_priority = parse_provider_priority(args.providers)
    expected = os.environ.get("ONNX_PROVIDER") or provider_priority[0]
    provider = configure_onnx_provider(provider_priority=provider_priority)
    if provider != expected and getattr(args, "gpu_fallback_policy", "auto") == "strict":
        raise ProviderFailure(f"Unavailable provider {expected}, selected {provider}")
    if provider == CPU and expected != CPU:
        policy = getattr(args, "gpu_fallback_policy", "auto")
        if policy == "retry":
            raise ProviderFailure(f"Unavailable provider {expected}")
        print("[run:provider] CPUExecutionProvider", flush=True)
    ort = get_onnxruntime()
    print(json.dumps({"requested_providers": provider_priority, "onnx_provider_preference": provider, "available_providers": list(runtime_providers(ort.get_available_providers)), "runtime_temp_dir": str(runtime_temp_dir)}), flush=True)
    KokoroClass = get_kokoro_class()
    print("[run:bootstrap] creating kokoro session...", flush=True)
    kokoro = create_engine(ort, KokoroClass, model_path, voices_path, provider, args)
    check_termination()
    active = kokoro.sess.get_providers()
    options = kokoro.sess.get_provider_options() if hasattr(kokoro.sess, "get_provider_options") else {}
    fields = {"device_id", "arena_extend_strategy", "gpu_mem_limit", "cudnn_conv_algo_search"}
    placement = {key: value for key, value in options.get(active[0], {}).items() if key in fields}
    print(json.dumps({"session_providers": active, "provider_options": placement}), flush=True)
    if args.warmup_text and args.warmup_text.strip():
        print("[run:warmup] start", flush=True)
        warmup_start = time.time()
        try:
            create_audio_with_retry(
                kokoro=kokoro,
                text=args.warmup_text.strip(),
                voice=args.voice,
                speed=args.speed,
                lang=args.lang,
                trim_mode=args.trim_mode,
            )
            print(f"[run:warmup] done elapsed={time.time() - warmup_start:.2f}s", flush=True)
        except Exception as exc:
            print(f"[run:warmup] failed error={exc}", flush=True)
            if kokoro.sess.get_providers()[0] != CPU and provider_error(exc):
                raise ProviderFailure(f"warmup failed: {exc}") from exc

    print(json.dumps({"event": "session_metrics", "initialization_seconds": time.monotonic() - initialized_at}), flush=True)
    return kokoro, model_identity


def main(args=None, *, runtime=None, source_document=None) -> int:
    if runtime is None and hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _interrupt_on_termination)
    args = parse_args() if args is None else args
    md_single_chapter = getattr(args, "md_single_chapter", False)
    max_chapter_chars = getattr(args, "max_chapter_chars", 0)
    md_chapter_heading_level = getattr(args, "md_chapter_heading_level", 0)
    max_phoneme_chars = getattr(args, "max_phoneme_chars", 0)
    if args.wav_to_mp3:
        wav_path = Path(args.wav_to_mp3).resolve()
        mp3_path = wav_path.with_suffix(".mp3")
        converted = write_mp3_from_wav(
            wav_path=wav_path,
            mp3_path=mp3_path,
            bitrate_kbps=args.mp3_bitrate,
            force=args.force,
        )
        print(json.dumps({"input_wav": str(wav_path), "output_mp3": str(converted), "bitrate_kbps": args.mp3_bitrate}), flush=True)
        return 0

    if not args.input or not args.output_dir:
        if not args.list_chapters:
            print("--input and --output-dir are required unless --wav-to-mp3 or --list-chapters is used.", file=sys.stderr)
            return 2
    if not args.input:
        print("--input is required.", file=sys.stderr)
        return 2

    text_start = getattr(args, "chapter_text_start", 0)
    text_end = getattr(args, "chapter_text_end", None)
    if (text_start or text_end is not None) and (args.chapter_index is None or text_end is None or text_start < 0 or text_end <= text_start):
        print("Chapter text ranges require --chapter-index and valid start/end offsets.", file=sys.stderr)
        return 2
    inputs = expand_inputs(args.input)
    if not inputs:
        print("No input files found.", file=sys.stderr)
        return 2
    missing = [path for path in inputs if not path.exists()]
    if missing:
        for path in missing:
            print(f"Missing input: {path}", file=sys.stderr)
        return 2

    readable = False
    if args.list_chapters:
        for source_path in inputs:
            document = _load_document_for_source(source_path, md_single_chapter, max_chapter_chars, md_chapter_heading_level)
            chapters = [chapter for chapter in document.chapters if chapter.text and chapter.text.strip()]
            if not chapters:
                continue
            readable = True
            if document.navigation:
                print("Table of contents")
                print_toc_tree(document.navigation)
            print_chapter_summary(source_path, chapters)
            print_output_structure_preview(source_path, chapters, document.navigation, args.output_dir)
        return 0 if readable else 2

    try:
        validate_output_names(args.output_subdir, args.output_name)
        validate_settings(**dict(vars(args), max_phoneme_chars=max_phoneme_chars))
        validate_source_outputs(inputs, args.output_subdir)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir).resolve()
    print(f"[run:init] inputs={len(inputs)} output_dir={output_dir} model_dir={Path(args.model_dir).resolve()}", flush=True)
    print(
        "[run:config] "
        f"voice={args.voice} speed={args.speed} max_chars={args.max_chars} "
        f"trim_mode={args.trim_mode} mp3_only={args.mp3_only} force={args.force}",
        flush=True,
    )

    for source_path in inputs:
        prepared_at = time.monotonic()
        if source_document is not None:
            document = source_document
        elif args.chapter_cache:
            try:
                document = SnapshotReader().load(args.chapter_cache, source_path,
                    markdown=(md_single_chapter, max_chapter_chars, md_chapter_heading_level))
            except (OSError, ValueError) as exc:
                print(f"Invalid chapter cache: {exc}", file=sys.stderr)
                return 2
        else:
            document = _load_document_for_source(source_path, md_single_chapter, max_chapter_chars, md_chapter_heading_level)
        chapters = document.chapters
        if not args.chapter_cache and any(not c.text or not c.text.strip() for c in chapters):
            filtered = [chapter for chapter in chapters if chapter.text and chapter.text.strip()]
            if len(filtered) != len(chapters):
                chapters = filtered
        if not chapters:
            print(f"Skipped {source_path}: no readable chapters after cleaning.", file=sys.stderr)
            continue

        readable = True
        if chapters is not document.chapters:
            document = SourceDocument(path=document.path, metadata=document.metadata, chapters=chapters, navigation=document.navigation)
        print(json.dumps({"event": "document_metrics", "preparation_seconds": time.monotonic() - prepared_at}), flush=True)
        if runtime is None:
            runtime = initialize_session(args, output_dir)
        kokoro, model_identity = runtime
        check_termination()
        audio_metadata = _audio_metadata_from_source(document)

        output_root_base = output_dir / slugify(source_path.stem)
        if args.chapter_index is not None:
            if args.chapter_index < 1 or args.chapter_index > len(chapters):
                print(f"Invalid --chapter-index {args.chapter_index} for {source_path}.", file=sys.stderr)
                return 2
            original_chapter = chapters[args.chapter_index - 1]
            if text_end is not None:
                try:
                    original_chapter = select_chapter_text(original_chapter, text_start, text_end)
                except ValueError as exc:
                    print(str(exc), file=sys.stderr)
                    return 2
            chapter_group = original_chapter.group
            output_name = args.output_name
            if not output_name or (not args.output_subdir and chapter_group):
                group_dir_map, chapter_numbers = build_output_layout(chapters, document.navigation)
                if not output_name:
                    output_name = f"{chapter_numbers[args.chapter_index]:02d}-{sanitize_filename_component(original_chapter.title)}"
            chapter_title = original_chapter.title
            chapter_subdir = Path(args.output_subdir) if args.output_subdir else Path()
            if not args.output_subdir and chapter_group:
                chapter_subdir = Path(slugify(source_path.stem)) / group_dir_map.get(chapter_group, Path(sanitize_filename_component(chapter_group)))
            elif not args.output_subdir:
                chapter_subdir = Path(slugify(source_path.stem))

            chapter_output_root = output_dir / chapter_subdir
            try:
                manifest = render_audio(
                    kokoro=kokoro,
                    chapters=[original_chapter],
                    base_output_dir=output_dir,
                    output_root=chapter_output_root,
                    group_dir_map={},
                    voice=args.voice,
                    lang=args.lang,
                    trim_mode=args.trim_mode,
                    speed=args.speed,
                    max_chars=args.max_chars,
                    max_phoneme_chars=max_phoneme_chars,
                    silence_ms=args.silence_ms,
                    max_part_minutes=args.max_part_minutes,
                    keep_chunks=args.keep_chunks,
                    mp3_only=args.mp3_only,
                    force=args.force,
                    audio_metadata=audio_metadata,
                    heartbeat_seconds=args.heartbeat_seconds,
                    final_stem_override=output_name,
                    max_parts_per_run=args.max_parts_per_run,
                    fresh=getattr(args, "fresh", False),
                    model_identity=model_identity,
                )
            except PartialRunComplete:
                return 75
            print(json.dumps({"source": str(source_path), "chapter_index": args.chapter_index, "chapter_title": chapter_title, "output_parts": manifest["parts"], "chunks": manifest["chunk_count"], "voice": manifest["voice"]}), flush=True)
            continue

        output_root = output_root_base
        try:
            manifest = render_audio(
                kokoro=kokoro,
                chapters=chapters,
                base_output_dir=output_dir,
                output_root=output_root,
                group_dir_map=_group_directory_map_for_source(document),
                voice=args.voice,
                lang=args.lang,
                trim_mode=args.trim_mode,
                speed=args.speed,
                max_chars=args.max_chars,
                max_phoneme_chars=max_phoneme_chars,
                silence_ms=args.silence_ms,
                max_part_minutes=args.max_part_minutes,
                keep_chunks=args.keep_chunks,
                mp3_only=args.mp3_only,
                force=args.force,
                audio_metadata=audio_metadata,
                heartbeat_seconds=args.heartbeat_seconds,
                max_parts_per_run=args.max_parts_per_run,
                fresh=getattr(args, "fresh", False),
                model_identity=model_identity,
            )
        except PartialRunComplete:
            return 75
        print(json.dumps({"source": str(source_path), "output_parts": manifest["parts"], "chunks": manifest["chunk_count"], "voice": manifest["voice"]}), flush=True)
    return 0 if readable else 2
