from pathlib import Path

from .scheduler_types import ChapterJob, WorkerConfig


def summarize_job_failure(job_log: Path) -> str | None:
    if not job_log.exists():
        return None

    # Search backward in bytes so a large historical log need not be decoded.
    with job_log.open("rb") as handle:
        pos = handle.seek(0, 2)
        start = end = None
        while pos:
            size = min(4096, pos)
            pos -= size
            handle.seek(pos)
            block = handle.read(size)
            if end is None:
                block = block.rstrip()
                if not block:
                    continue
                end = pos + len(block)
            boundary = block.rfind(b"\n")
            content = block[boundary + 1:].lstrip()
            if content:
                start = pos + len(block) - len(content)
            if boundary >= 0:
                break
        if start is None:
            return None
        handle.seek(start)
        # Four bytes per character suffice for a 240-character UTF-8 preview.
        return handle.read(min(960, end - start)).decode("utf-8", errors="replace").strip()[:240]


def print_final_job_failure(worker: WorkerConfig, job: ChapterJob, job_log: Path) -> None:
    try:
        summary = summarize_job_failure(job_log)
    except OSError as exc:
        summary = f"Cannot read job log: {exc}"
    if summary:
        print(f"[batch:error] worker={worker.name} chapter={job.chapter_index} detail={summary}", flush=True)
    print(f"[batch:error] worker={worker.name} chapter={job.chapter_index} log={job_log}", flush=True)


