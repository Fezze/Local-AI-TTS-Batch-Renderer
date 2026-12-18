"""Equivalence and lifecycle tests for indexed dispatch and source planning."""
from pathlib import Path
from random import Random
from threading import Event
from types import SimpleNamespace
import json
import sys

import pytest

from local_tts_renderer import duration_planning as duration
from local_tts_renderer import scheduler_jobs as jobs, scheduler_core as core
from local_tts_renderer import scheduler_pipeline as pipeline
from local_tts_renderer import scheduler_runtime as runtime
from local_tts_renderer import work_planning as work
from local_tts_renderer.scheduler_queue import CPU, PendingJobs, select_list, is_short_section_title
from local_tts_renderer.scheduler_types import ChapterJob
from test_scheduler_recovery import context  # noqa: F401

GPU = "CUDAExecutionProvider"


def make_job(i, **kw):
    return ChapterJob(Path("book.md"), i, "Chapter", "book", f"{i:02d}-Chapter", 300, 4, **kw)


def reference_choice(items, provider, budget, gpu_active, limit, short_first):
    key = lambda j: (j.estimated_chunks, j.estimated_chars, j.chapter_index)
    eligible = [j for j in items if j.preferred_provider in (None, provider)]
    if provider != CPU:
        return (min if short_first else max)(eligible, key=key, default=None)
    priority = [j for j in eligible if j.preferred_provider == CPU]
    if priority:
        return min(priority, key=key)
    ready = [j for j in eligible if is_short_section_title(j.chapter_title)
             or (j.segment_count > 1 and (j.output_part_minutes is not None or j.estimated_chars <= limit))
             or (j.estimated_chars <= limit and j.estimated_chunks <= budget)]
    return min(ready or ([] if gpu_active else items), key=key, default=None)


@pytest.mark.parametrize("short_first", [True, False])
def test_indexed_choice_matches_legacy_order_and_stable_ties(short_first):
    rng = Random(197)
    items = []
    queue = PendingJobs([], 500, short_first)
    for i in range(250):
        job = make_job(i % 8, preferred_provider=rng.choice([CPU, GPU, None, None]),
                       segment_count=rng.choice([1, 2]), output_part_minutes=rng.choice([None, 1.0]))
        job.estimated_chunks = rng.choice([1, 2, 4, 7])
        job.estimated_chars = rng.choice([100, 500, 950])
        job.chapter_title = rng.choice(["Introduction", "Normal chapter"])
        items.append(job)
        queue.append(job)
    while items:
        provider = rng.choice([GPU, CPU])
        budget = rng.choice([1, 3, 5])
        active = rng.choice([True, False])
        expected = reference_choice(items, provider, budget, active, 500, short_first)
        pos = select_list(items, provider, budget, active, 500, short_first)
        ticket = queue.select(provider, budget, active)
        if expected is None:
            assert ticket is None and pos is None
            continue
        assert queue.pop(ticket) is expected is items.pop(pos)
        assert len(queue) == len(items)
    assert not queue._heaps


def test_cpu_idle_deadline_and_retry_reinsertion(monkeypatch):
    monkeypatch.setattr(jobs.time, "time", lambda: 100)
    job = make_job(1)
    queue = PendingJobs([job], 500, False)
    assert queue.select(CPU, 1, True) is None
    assert jobs.cpu_idle_wait_seconds(queue, 100, 500) == 3 * jobs.CPU_IDLE_STEP_SECONDS
    ticket = queue.select(GPU, 0, True)
    assert queue.pop(ticket) is job
    with pytest.raises(IndexError):
        queue.pop(ticket)
    job.preferred_provider = CPU
    queue.append(job)
    with pytest.raises(IndexError):
        queue.pop(ticket)
    assert queue.select(GPU, 0, False) is None
    assert queue.pop(queue.select(CPU, 1, True)) is job


def test_no_cooldown_wait_or_redundant_wakeup(context, monkeypatch):
    context["pending_jobs"].clear()
    context["statuses"]["cpu-1"].idle_since = float("inf")
    monkeypatch.setattr(context["scheduler_condition"], "wait", lambda **kw: pytest.fail("empty batch waited"))
    runtime.run_worker(**context)
    condition = context["scheduler_condition"]
    context["counters"]["active"] = 2
    monkeypatch.setattr(condition, "notify_all", lambda: pytest.fail("unnecessary wakeup"))
    with runtime._active_slot(context["worker"], context["statuses"], context["counters"], condition):
        pass


def original_ranges(text, target):
    if len(text) <= target:
        return [(0, len(text))]
    paragraphs, sentences = work.text_boundaries(text)
    boundaries = sorted(set(paragraphs + sentences + [len(text)]))
    result = []
    start = 0
    while start < len(text):
        stop = start + target
        if stop >= len(text):
            end = len(text)
        else:
            choices = [p for p in paragraphs if start < p <= stop and text[start:p].strip()]
            choices = choices or [p for p in sentences if start < p <= stop and text[start:p].strip()]
            end = max(choices) if choices else next(p for p in boundaries if p > start and text[start:p].strip())
        if not text[end:].strip():
            end = len(text)
        result.append((start, end))
        start = end
    return result


def test_character_plan_preserves_exact_whitespace_and_abbreviations():
    rng = Random(133)
    assert work.text_boundaries("Dr. Smith. A. Brown.") == ([], [11])
    for _ in range(60):
        text = "".join(rng.choices(["\n\n", " One. ", "Two!", "Something. ", "Dr. Who? ", "’", " "], k=20))
        for target in [1, 7, 21, len(text) + 1]:
            assert work.natural_text_ranges(text, target) == original_ranges(text, target)


def test_short_duration_skips_boundaries_and_long_plan_reuses_endpoints(monkeypatch):
    settings = duration.duration_plan_settings(1, 1, 0, 120)
    with monkeypatch.context() as scope:
        scope.setattr(duration, "text_boundaries", lambda _: pytest.fail("unnecessary scan"))
        assert duration.duration_text_ranges("One word.", settings) == [(0, 9)]
    seen = []
    def lookup(words, end):
        assert words.typecode == "Q"
        seen.append(end)
        return 1
    monkeypatch.setattr(duration, "bisect_right", lookup)
    text = "Sentence.\n\n" * 500
    settings["silence_ms"] = 2000
    duration.duration_text_ranges(text, settings)
    assert seen.count(11) == 1


def test_existing_checkpoint_skips_duration_estimation(tmp_path, monkeypatch):
    source = tmp_path / "book.md"
    source.write_text("# Chapter\n\nHello.")
    out = tmp_path / "out"
    planned, _, _ = jobs.build_jobs([source], out, False)
    job = planned[0]
    checkpoint = out / job.output_subdir / (job.output_name + ".resume.json")
    checkpoint.parent.mkdir(exist_ok=True)
    checkpoint.write_text('{"render_max_chars": 123}')
    monkeypatch.setattr(jobs, "duration_text_ranges", lambda *_: pytest.fail("discarded duration plan"))
    pending, _, _ = jobs.build_jobs([source], out, False)
    assert pending[0].render_max_chars == 123


def test_scan_budget_and_bounded_submission(tmp_path, monkeypatch):
    small = [tmp_path / f"{i}.md" for i in range(5)]
    for path in small:
        path.touch()
    assert pipeline.scan_workers(small) == 1
    small[0].write_bytes(b"x" * 300000)
    monkeypatch.setattr(pipeline, "available_memory", lambda: 64 << 20)
    assert pipeline.scan_workers(small) == 1
    monkeypatch.setattr(pipeline, "scan_workers", lambda _: 2)
    calls = []
    plans = pipeline.source_plans(small, lambda p: calls.append(p) or p, ordered=True)
    assert next(plans) == small[0]
    assert len(calls) <= 2
    assert list(plans) == small[1:]


@pytest.mark.parametrize("invalid", [False, True])
def test_batch_begins_before_last_source_and_reports_late_failure(tmp_path, monkeypatch, invalid):
    paths = [tmp_path / "early.md", tmp_path / "late.md"]
    for p in paths:
        p.write_text("# Chapter\n\nReadable text.")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["batch", "--input", *map(str, paths), "--out", str(out),
                          "--model-dir", str(tmp_path / "models"), "--gpu-workers", "0",
                          "--cpu-workers", "1", "--no-console-controls"])
    started = Event()
    original = core.build_jobs

    def build(inputs, *a, **kw):
        if inputs[0] == paths[1]:
            assert started.wait(5)
            if invalid:
                raise ValueError("late source rejected")
        return original(inputs, *a, **kw)

    def spawn(cmd, **kw):
        started.set()
        return SimpleNamespace(stdout=[], poll=lambda: 0, returncode=0, wait=lambda timeout: 0)

    monkeypatch.setattr(core, "build_jobs", build)
    monkeypatch.setattr(runtime.subprocess, "Popen", spawn)
    monkeypatch.setattr(sys, "argv", sys.argv + ["--worker-mode", "subprocess"])
    assert core.main() == (2 if invalid else 0)
    finish = json.loads((out / "runner.jsonl").read_text().splitlines()[-1])
    assert finish["done"] == (1 if invalid else 2)
    assert ("planning_error" in finish) == invalid
    assert finish["pending"] == 0
