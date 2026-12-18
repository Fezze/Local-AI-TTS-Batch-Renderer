from __future__ import annotations

import argparse
import json
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def normalize_title(value: str) -> str:
    value = unicodedata.normalize("NFC", value).casefold()
    return " ".join(re.findall(r"[^\W_]+", value))


def filename_title(path: Path) -> str:
    return re.sub(r"^\d+(?:-\d+)*\s*-\s*", "", path.stem)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_root_audio(root_dir: Path) -> list[Path]:
    return sorted(
        [path for path in root_dir.glob("*.mp3") if not path.is_symlink() and path.is_file()],
        key=lambda path: path.name.lower(),
    )


def iter_tree_audio(root_dir: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in root_dir.rglob("*.mp3")
            if not path.is_symlink() and path.is_file() and path.parent != root_dir
        ],
        key=lambda path: str(path.relative_to(root_dir)).lower(),
    )


def build_tree_index(tree_audio: list[Path], root_dir: Path) -> list[tuple[Path, str]]:
    indexed: list[tuple[Path, str]] = []
    for path in tree_audio:
        indexed.append((path, normalize_title(filename_title(path))))
    return indexed


def choose_target(root_title: str, tree_index: list[tuple[Path, str]], used: set[Path]) -> Path | None:
    normalized = normalize_title(root_title)
    if not normalized:
        return None

    matches = [path for path, title in tree_index if title == normalized]
    return matches[0] if len(matches) == 1 and matches[0] not in used else None


def manifest_titles(root: Path):
    base = root.parent.parent
    book = base / root.name
    titles = defaultdict(set)
    for manifest in [book.with_name(book.name + ".json"), *book.rglob("*.json")]:
        if not manifest.is_file() or manifest.is_symlink():
            continue
        try:
            payload = load_json(manifest)
        except (ValueError, OSError):
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("parts"), list):
            continue
        for part in payload["parts"]:
            if not isinstance(part, dict) or not isinstance(part.get("mp3_path"), str):
                continue
            path = base / part["mp3_path"]
            if not path.is_relative_to(root) or ".." in path.parts or path.suffix.lower() != ".mp3":
                continue
            names = part.get("chapter_titles")
            if isinstance(names, list) and all(isinstance(name, str) for name in names):
                titles[path].update(names)
    return {path: next(iter(values)) if len(values) == 1 else "" for path, values in titles.items()}


def safe_move_replace(src: Path, dst: Path, quarantine_root: Path) -> Path | None:
    if src == dst or not src.is_file() or src.is_symlink() or dst.is_symlink():
        raise ValueError(f"Unsafe move: {src} -> {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if dst.exists():
        if not dst.is_file():
            raise ValueError(f"Invalid destination: {dst}")
        quarantine_root.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(dir=quarantine_root, prefix="repair-"))
        relative = dst.relative_to(src.parent) if dst.is_relative_to(src.parent) else Path(dst.name)
        backup = run / relative
        backup.parent.mkdir(parents=True, exist_ok=True)
        dst.replace(backup)
    try:
        src.replace(dst)
    except BaseException:
        if backup is not None:
            backup.replace(dst)
        raise
    return backup


def apply_moves(mappings, quarantine_dir):
    completed = []
    try:
        for source, target in mappings:
            backup = safe_move_replace(source, target, quarantine_dir)
            completed.append((source, target, backup))
    except BaseException:
        for source, target, backup in reversed(completed):
            target.replace(source)
            if backup is not None:
                backup.replace(target)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair EPUB output layout by moving root audio into canonical tree paths.")
    parser.add_argument("--source-dir", required=True, help="Path to out/mp3/<source> directory.")
    parser.add_argument("--quarantine-dir", help="Directory to store replaced files.")
    parser.add_argument("--apply", action="store_true", help="Perform moves instead of dry-run.")
    args = parser.parse_args()

    source_dir = Path(args.source_dir).resolve()
    if not source_dir.exists():
        raise FileNotFoundError(source_dir)

    quarantine_dir = Path(args.quarantine_dir).resolve() if args.quarantine_dir else source_dir.parent.parent / "_quarantine" / source_dir.name
    root_audio = iter_root_audio(source_dir)
    tree_audio = iter_tree_audio(source_dir)
    if quarantine_dir.is_relative_to(source_dir):
        raise ValueError("Keep the quarantine outside the audio tree")
    titles = manifest_titles(source_dir)
    tree_index = [(path, normalize_title(titles.get(path, filename_title(path)))) for path in tree_audio]
    proposals = [(src, choose_target(titles.get(src, filename_title(src)), tree_index, set())) for src in root_audio]
    counts = Counter(target for _, target in proposals)
    mappings = [(src, target) for src, target in proposals if target and counts[target] == 1]
    unmatched = [src for src, target in proposals if not target or counts[target] != 1]

    print(json.dumps({
        "source_dir": str(source_dir),
        "root_audio": len(root_audio),
        "tree_audio": len(tree_audio),
        "mappings": len(mappings),
        "unmatched": len(unmatched),
        "apply": args.apply,
    }, ensure_ascii=False))

    for root_file, target in mappings:
        print(json.dumps({"root": root_file.name, "target": str(target.relative_to(source_dir))}, ensure_ascii=False))

    if unmatched:
        print(json.dumps({"unmatched_files": [path.name for path in unmatched]}, ensure_ascii=False))

    if not args.apply:
        return 0

    apply_moves(mappings, quarantine_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
