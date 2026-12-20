# Architecture

## Processing flow

```text
Markdown / EPUB
      |
      v
sources registry -> SourceDocument -> single CLI or batch scheduler
                                         |
                                         v
                                    render_audio
                                         |
                                         v
                              audio + JSON manifest
```

All source formats must normalize into `SourceDocument`, `SourceMetadata`,
`SourceChapter`, and optional `SourceNavigationNode` objects before orchestration.
CLI and scheduler code must not branch on individual file extensions.

## Module ownership

| Area | Owner modules |
| --- | --- |
| Source normalization | `sources/registry.py`, `sources/markdown.py`, `sources/epub.py`, `sources/epub_navigation.py`, `sources/epub_structure.py`, `sources/model.py` |
| Source-agnostic naming and grouping | `document_helpers.py` |
| Input glob expansion, collision checks and cache identity | `input_paths.py` |
| Natural worker text ranges and immutable work-plan identity | `work_planning.py`, `work_plan_state.py` |
| Atomic local file publication | `atomic_io.py` |
| Model provisioning and validation | `model_bootstrap.py` |
| Single-run argument/runtime bootstrap | `cli_runtime.py` |
| Single-run orchestration | `cli_entry.py` |
| Chunking and rendering | `cli_chunking_utils.py`, `cli_audio_utils.py`, `cli_part_writer.py`, `cli_render_flow.py` |
| Resume state and scoped cleanup | `cli_resume.py`, `cli_render_cleanup.py` |
| Batch arguments, scan cache and planning | `scheduler_args.py`, `scheduler_scan.py`, `scheduler_completion.py`, `scheduler_jobs.py`, `scheduler_setup.py` |
| Persistent task transport and server | `worker_client.py`, `worker_server.py` |
| Persistent phonemizer reuse | `worker_tokenizer.py` |
| Immutable worker documents and memory metrics | `worker_snapshot.py`, `worker_metrics.py` |
| Batch worker lifecycle | `scheduler_runtime.py`, `scheduler_process.py`, `scheduler_logging.py` |
| Worker progress deadline and failure presentation | `scheduler_progress.py`, `scheduler_failures.py` |
| Composition root | `scheduler_core.py` |

`input_parsers.py`, `cli_core.py`, `render.py`, `chunking.py`, `cli.py`, and
`scheduler.py` are compatibility surfaces. They must stay small and must not
become implementation owners.

## Stable public surface

The intended stable entrypoints are:

- `local_tts_renderer.tts_main`
- `local_tts_renderer.batch_main`
- `local_tts_renderer.cli.main`
- `local_tts_renderer.scheduler.main`
- `local_tts_renderer.sources.load_source`
- `local_tts_renderer.sources.supported_suffixes`

Compatibility exports are protected by architecture tests. New internal code
should import from the owning module rather than a compatibility facade.

## Invariants

- Rendering changes require a regression test or behavior snapshot.
- Production code files must remain at or below 500 lines.
- New input formats are registered ingesters returning `SourceDocument`.
- Worker snapshots contain the normalized chapters, metadata and navigation
  supplied by the source registry. The worker checks snapshot identity before use.
- Source scan caches contain normalized documents and are invalidated when the
  source file or ingestion options change. Identity includes a SHA-256 content
  digest, so preserving size and modification time cannot conceal edits. The cache
  version also changes when normalized ingestion semantics change.
- Output manifests and chunking snapshots are compatibility artifacts, not
  incidental test data.
- Relative intra-package imports are the project convention.

## Accepted decisions

- Markdown and EPUB ingestion use a shared normalized source model.
- Markdown-only options are contained in `MarkdownIngestOptions`.
- CLI and batch orchestration use the source registry instead of format-specific
  branches.
- Legacy import surfaces remain explicit shims until a deliberate compatibility
  break is planned.
- Model artifacts are checksum-validated, published atomically, and protected by
  a cross-process bootstrap lock.
- Resume checkpoints are atomic, fingerprinted against source, model identity,
  and output-affecting configuration. Chunk size stays pinned across partial
  continuation and worker retry.
- Final manifests are published atomically and count as complete only when their
  source content, chunk/part coverage, and owned non-empty artifacts validate.
- Cleanup derives owned paths from the job output identity; paths embedded in a
  checkpoint or manifest never grant deletion authority.
- Batch completion is unsuccessful whenever jobs fail or remain pending, and
  final logs retain all three job counts.
- Batch workers receive an explicit MP3-only or MP3+WAV flag.
- Reject colliding source output slugs within an invocation before cache/output
  mutation; preserve legacy output names instead of automatically renaming them.
  Chapter cache filenames include a SHA-256 hash of the resolved source path.
- Installed and checkout batch workers execute the CLI module. The scheduler
  passes its package root through PYTHONPATH; the legacy script_path argument
  remains accepted by worker-command helpers for compatibility.
- Packaging reads dependencies from requirements.txt and retains the existing GPU
  profile. Setup/start wrappers use repository-relative paths; direct CLI commands
  use caller-relative paths. Both default to `out`.
- An optional monotonic progress deadline starts at the render-start event. Only
  increasing completed-chunk counts reset it. It is disabled by default and uses
  existing worker termination/retry behavior when enabled.
- NCX links resolve relative to the NCX document. TOC recursion shares its lookup
  even when a parent has no link; spine order remains the reading order.
- EPUB resource boundaries do not imply logical chapter boundaries. Navigation
  targets keep fragments; EPUB 3 toc navigation takes precedence over NCX. Exact
  navigation fragments define sections, with semantic markers/headings as fallback.
  A single navigation target does not suppress later headings. An empty chapter
  anchor remains pending across resource boundaries until its text arrives.
  Unmarked resources continue the preceding section in spine order. Block paragraphs
  retain separation while inline elements retain text continuity.
- A SourceChapter represents logical content. A ChapterJob may select an exact
  [text_start, text_end) range of that chapter; it never invents a source chapter.
  Workers receive these offsets alongside the original chapter index and cache.
- Batch task sizing defaults to automatic duration estimation (`job_max_chars=None`).
  `duration_planning.py` estimates cumulative word time at 190 WPM scaled by speed,
  plus inter-chunk silence. This calibration is based on actual af_bella output
  at speed 0.9 (roughly 169 WPM); the previous 150 WPM baseline yielded parts
  around 24 minutes. There is no reference-file option or automatic history scan. Natural boundaries near the target (default 30 minutes,
  +/-10%) define tasks before workers start; all text ranges concatenate exactly
  to the original chapter. Headings stay with following text. This heuristic is
  not a guarantee of exact durations for unseen text.
- Automatic jobs carry an output duration cap of target * 1.1 to avoid small
  estimation overruns creating short extra parts. The renderer still closes at
  a complete inference-chunk boundary. Short chapters/tails remain shorter.
  Automatic multi-segment tasks are eligible for CPU workers regardless of the
  whole-chapter CPU character budget, allowing GPU and CPU workers to cooperate.
- Explicit positive character targets retain paragraph/sentence splitting and the
  original audio limit. Explicit zero disables task splitting. Inference chunks
  remain independent. Unsplit manual plans retain their signature format. Split plans use signature
  version 2 to prevent mixing legacy segment suffixes with standard part names.
- Planned part ordinals use the standard chapter/part name (`04-01 - Title`).
  Actual duration overflow adds a numeric child level (`04-01-02 - Title`),
  preserving order and ownership without renumbering concurrently written files.
  `part_naming.py` is shared by planning, audio paths and cleanup.
- Part ordinals determine output and log identity independently of completion
  order. Checkpoints fingerprint the selected text; retries keep the same range and
  chunk size. An existing unsplit checkpoint keeps its original task identity.
- A saved source/work-size signature rejects incompatible plans before rendering.
  Automatic signatures also include estimator version, duration, speed, pauses,
  planning chunk size, calibrated rate and tolerance. Boundaries are deterministic and never
  retuned mid-run from observed durations; worker count does not affect them.
  Changing source content, task mode or automatic planning settings requires a new
  output directory.
  --fresh discards rendering progress without changing that plan.
- Batch interruption stops queue selection and retries before terminating workers.
  Process creation/registration and the stop request share the scheduler lock;
  workers waiting for GPU bootstrap also check the stop request before spawning.
  Worker threads finish before temporary directories are removed. Forced termination
  only guarantees access to checkpoints already written.
- Persistent sessions live inside individual worker processes; no session is shared
  across providers or scheduler threads. `cli_entry.initialize_session` is separate
  from task execution; both worker modes call the same renderer.
- Persistent workers reuse one eSpeak backend for the current language. Repeated
  high-level phonemizer calls otherwise load additional native library copies.
  The adapter preserves Kokoro normalization, vocabulary filtering, punctuation,
  stress, line handling and separators; a real-backend regression compares phonemes.
  No allocator, model, provider or inference precision settings are changed.
- The private worker module reads JSON Lines commands on stdin. Render commands carry
  `job_id`, `attempt`, CLI arguments and the document snapshot path; `shutdown` closes
  an idle worker. Stdout is reserved for `ready`, `progress`, `result`, and `error`
  events with matching job/attempt identity. Native stdout and ordinary Python logs
  go to stderr, which is drained independently. A malformed or mismatched event
  invalidates the session.
- Content-addressed document snapshots include source path, metadata, chapters and
  navigation. Their digest is verified on load. Workers retain only the last loaded
  document, and never reparse a source for another segment from that snapshot.
  The scheduler supplies the same snapshot to both worker modes.
- Each task has a finite transport stream and a fresh progress watchdog. Idle
  persistent processes stay registered for shutdown. GPU bootstrap serialization
  ends at `ready`; bootstrap silence and active-task deadlines remain separate.
  Failures and timeouts discard the session before the existing retry policy runs.
  Partial completion (75) may continue in the same healthy session.
- Numbered audio part ownership recognizes both spaced and compact hyphen forms
  already emitted by the writer; this preserves filenames and safe partial-run
  continuation without granting ownership of neighboring segment names.
- Mode promotion is gated by full regressions and a lower median real-inference
  benchmark time. The subprocess mode stays available for diagnostics. Timing and
  sampled memory measurements do not change render settings or chunk boundaries.
- Future formats and TTS models must first define a tested contract; they should
  not expand existing orchestration modules with new branches.

Active architectural work is tracked in [../BACKLOG.md](../BACKLOG.md), especially
items `B-201`, `B-301`, and `B-302`.

EPUB navigation reference: [W3C EPUB 3.3](https://www.w3.org/TR/epub-33/).

## Incremental batch dispatch

The scheduler checks output identities for all inputs before starting work. Small
source lists are read serially. Larger ones use a bounded thread pool sized for
CPU and memory availability. The public planning API retains input order. Batch
execution can consume a completed source while others are still being scanned.
The initial totals are provisional. A late planning error returns a nonzero exit
code and reports the error after already admitted jobs have drained.

Stable heap tickets preserve priority and tie order. Dedicated indexes cover
preferred CPU work, immediately eligible jobs, budget-limited jobs, GPU routes
and the idle fallback. A ticket can only be claimed once. The dispatcher avoids
holding the condition during process creation, diagnostics or disk cleanup.

The startup scripts run bootstrap, optional diagnostics and the entry point in
one interpreter. SHA-256 validation is reused within a launch for matching file
identities. The batch parent shares the verified identities with its workers.
Changes invalidate the match and downloads still require the exclusive lock.
Persistent workers reuse their parser, heartbeat timer and output reader.
A bounded queue applies backpressure. Abandoning a monitor releases blocked
producers so the process can drain and exit. Job logs flush on errors, at
periodic intervals and at task completion.

## Execution resources and ordered audio

A worker owns its ONNX session. In shared CUDA mode the scheduler folds workers
assigned to the same device into one process and maps their concurrency to up
to four parallel calls on that session. Each process still renders one job at
a time. A per-device file lock in the run directory protects session creation
when startup serialization is enabled. CPU fallback replaces the session
without changing the provider list on a session in use by another thread.
The scheduler receives explicit device activity and fallback events.

A single producer can prepare phonemes ahead of inference. Tokenization is
serialized per session. A bounded set of futures lets inference overlap the
ordered audio consumer, which alone writes samples, publishes files, updates
progress and advances checkpoints. Speculative work never commits output.
A failed or partial render cancels queued work and drains running calls.
The Kokoro adapter preserves the installed 0.4.7 split algorithm, token padding,
voice selection by token count, input types, speed and optional trimming.

### Worker identity and recovery

The run assigns each worker a provider and a device. A process can switch to
CPU after a recognized provider failure. One thread creates the replacement
while other callers wait. CPU calls are serialized after takeover. An already
running GPU call can finish and still supplies its original ordered result.
A fresh process starts with the assigned provider. A strict retry retains its
GPU requirement even when no GPU is active. A locked CPU retry requires a live
dedicated CPU worker.

A queue claim and the active status update share a critical section. New jobs
wake all waiters because a selected waiter might be ineligible. GPU activity
begins inside the per-device bootstrap lock. Idle waits, voice loading and CPU
session creation are outside the native GPU activity interval.

The persistent worker checks source identity, Markdown settings and session
configuration before reporting reuse. It restores the caller's argument list
at shutdown. On long installation paths the phonemizer uses a process-private
short directory with the same bundled eSpeak data. Directory symlinks do not
solve this issue because the wrapper resolves them before calling eSpeak.

A render owns its prepared text cache. Cached inputs are read-only to ORT.
A cancelled write between audio and silence discards the incomplete part.
Only an ordered complete chunk advances progress. Cleanup stops heartbeats,
aborts unfinished output and drains active calls while retaining the first
failure and attaching later cleanup errors as notes.
