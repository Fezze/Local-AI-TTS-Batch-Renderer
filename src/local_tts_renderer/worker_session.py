"""Worker-local argument templates and a reusable heartbeat timer."""
from copy import deepcopy
from contextlib import contextmanager
import threading
from time import monotonic


class WorkerArguments:
    # Only fields emitted as single values by build_worker_command can vary
    # without another full parse. Changes in option layout invalidate the template.
    dynamic = {
        "--input": lambda value: [value], "--chapter-index": int,
        "--output-subdir": str, "--output-name": str, "--max-chars": int,
        "--max-part-minutes": float, "--chapter-text-start": int,
        "--chapter-text-end": int, "--chapter-cache": str,
    }

    def __init__(self):
        self.template = None
        self.keys = None
        self.slots = {}

    def parse(self, argv, full_parse):
        if self.keys is not None and len(argv) == len(self.keys):
            if all(value == self.keys[i] or (i in self.slots and not value.startswith("-"))
                   for i, value in enumerate(argv)):
                args = deepcopy(self.template)
                try:
                    for index, (name, convert) in self.slots.items():
                        if argv[index] != self.keys[index]:
                            setattr(args, name, convert(argv[index]))
                    return args
                except ValueError:
                    pass
        parsed = full_parse()
        self.keys = tuple(argv)
        self.template = deepcopy(parsed)
        self.slots = {index + 1: (flag[2:].replace("-", "_"), self.dynamic[flag])
                      for index, flag in enumerate(argv[:-1]) if flag in self.dynamic}
        if (len(parsed.input or []) != 1 or "--" in argv or
                len({name for name, _ in self.slots.values()}) != len(self.slots)):
            self.keys = None
        return parsed


class Heartbeat:
    def __init__(self):
        self.condition = threading.Condition()
        self.thread = None
        self.closed = False
        self.emit = None

    def schedule(self, interval, emit):
        with self.condition:
            if self.closed or self.emit is not None:
                raise RuntimeError("Heartbeat already scheduled or closed")
            self.emit = emit
            self.interval = interval
            self.deadline = monotonic() + interval
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, name="tts-heartbeat", daemon=True)
                self.thread.start()
            self.condition.notify()
        return self

    def set(self):
        with self.condition:
            self.emit = None
            self.condition.notify()

    def _run(self):
        with self.condition:
            while not self.closed:
                if self.emit is None:
                    self.condition.wait()
                elif (delay := self.deadline - monotonic()) > 0:
                    self.condition.wait(min(delay, threading.TIMEOUT_MAX))
                else:
                    callback = self.emit
                    self.deadline += self.interval
                    self.condition.release()
                    try:
                        callback()
                    except Exception:
                        # Disable a failed output sink until the next render.
                        with self.condition:
                            if self.emit is callback:
                                self.emit = None
                    finally:
                        self.condition.acquire()
                        if self.emit is callback and self.deadline <= monotonic():
                            self.deadline = monotonic() + self.interval

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        if self.thread:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("Heartbeat output did not stop")


_session = threading.local()


def session_timer():
    return getattr(_session, "timer", None)


@contextmanager
def worker_timer():
    previous = session_timer()
    _session.timer = timer = Heartbeat()
    try:
        yield
    finally:
        _session.timer = previous
        timer.close()
