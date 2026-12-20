"""Private JSON Lines worker protocol; stdout is reserved for events."""
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

from . import cli_entry
from .execution_options import OPTIONS
from .cli_render_flow import check_termination, request_termination
from .scheduler_logging import PROGRESS_RE
from .worker_snapshot import SnapshotReader
from .worker_session import WorkerArguments, worker_timer
from .worker_metrics import current_rss_bytes


class EventOutput:
    def __init__(self, emit):
        self.emit = emit
        self.local = threading.local()

    def write(self, text):
        pending = getattr(self.local, 'pending', '') + text
        lines = pending.split('\n')
        self.local.pending = lines.pop()
        for line in lines:
            if line.startswith(('[run:render]', '[run:device]', '[run:provider]')) or PROGRESS_RE.match(line) or '"heartbeat"' in line:
                self.emit('progress', line=line)
            else:
                print(line, file=sys.stderr, flush=True)
        return len(text)

    def flush(self):
        sys.stderr.flush()


@worker_timer()
def serve(commands, output):
    arguments = WorkerArguments()
    runtime = None
    snapshots = SnapshotReader()
    active = False
    stopping = False
    job_id, attempt = None, 0
    lock = threading.Lock()

    def emit(event, **payload):
        with lock:
            output.write(json.dumps(dict(event=event, job_id=job_id, attempt=attempt, **payload)) + '\n')
            output.flush()

    def terminate(_signal, _frame):
        nonlocal stopping
        stopping = True
        if active:
            request_termination()
        else:
            raise SystemExit(0)

    original_argv = sys.argv
    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        for raw in commands:
            try:
                command = json.loads(raw)
                if not isinstance(command, dict) or command.get("command") not in ("render", "shutdown"):
                    raise ValueError("Unknown worker command")
                if command["command"] == "render" and not {"job_id", "attempt", "argv", "snapshot"} <= command.keys():
                    raise ValueError("Incomplete render command")
            except ValueError as exc:
                job_id = attempt = None
                emit("error", returncode=1, error=str(exc))
                break
            if command.get('command') == 'shutdown':
                break
            job_id, attempt = command['job_id'], command['attempt']
            started = time.monotonic()
            try:
                active = True
                if not isinstance(command["argv"], list) or not all(isinstance(v, str) for v in command["argv"]):
                    raise ValueError("Expected worker arguments as a list of strings")
                sys.argv = ['worker', *command['argv']]
                with redirect_stdout(EventOutput(emit)):
                    args = arguments.parse(command["argv"], cli_entry.parse_args)
                    if not args.input or len(args.input) != 1:
                        raise ValueError("Expected one worker input")
                    args._persistent_worker = True
                    settings = (args.model_dir, args.voice, args.speed, args.lang, args.providers,
                                tuple(getattr(args, key.replace("-", "_"), None) for key in OPTIONS))
                    if runtime is not None and settings != session_settings:
                        raise ValueError("Persistent worker session settings changed")
                    prepared = time.monotonic()
                    document = snapshots.load(command['snapshot'], args.input[0],
                                              markdown=(args.md_single_chapter, args.max_chapter_chars,
                                                        args.md_chapter_heading_level))
                    preparation_seconds = time.monotonic() - prepared
                    check_termination()
                    if runtime is None:
                        session_settings = settings
                        runtime = cli_entry.initialize_session(args, Path(args.output_dir).resolve())
                        check_termination()
                        emit('ready', initialization_seconds=time.monotonic() - started,
                             providers=runtime[0].sess.get_providers(), pid=os.getpid())
                    else:
                        emit('ready', initialization_seconds=0.0, reused=True, pid=os.getpid(),
                             providers=runtime[0].sess.get_providers())
                    check_termination()
                    result = cli_entry.main(args, runtime=runtime, source_document=document)
                try:
                    rss = current_rss_bytes()
                except Exception:
                    rss = None
                emit('result', returncode=result, preparation_seconds=preparation_seconds,
                     elapsed_seconds=time.monotonic() - started, rss_bytes=rss)
                active = False
                if result not in (0, 75) or stopping:
                    break
            except BaseException as exc:
                code = 130 if isinstance(exc, KeyboardInterrupt) else 1
                emit('error', returncode=code, error=repr(exc))
                break
    finally:
        sys.argv = original_argv
        signal.signal(signal.SIGTERM, previous)


def main():
    # Native libraries may write fd 1 directly. Keep them off the protocol pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1, encoding='utf-8') as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        serve(sys.stdin, protocol)


if __name__ == '__main__':
    main()
