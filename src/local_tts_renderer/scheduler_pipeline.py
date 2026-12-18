"""Bounded, incremental planning for independent sources."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import suppress
import os
from pathlib import Path


def available_memory():
    limits = []
    with suppress(OSError, ValueError, IndexError):
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                limits.append(int(line.split()[1]) * 1024)
                break
    with suppress(OSError, ValueError):
        group = Path('/sys/fs/cgroup')
        limits.append(int((group / 'memory.max').read_text()) - int((group / 'memory.current').read_text()))
    if os.name == 'nt':
        import ctypes
        info = (ctypes.c_ulonglong * 8)()
        info[0] = ctypes.sizeof(info)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            limits.append(info[2])
    return min(limits, default=512 << 20)


def scan_workers(paths):
    if len(paths) < 2:
        return 1
    largest = 0
    total = 0
    for path in paths:
        size = path.stat().st_size
        total += size
        largest = max(largest, size)
    if total < 256 * 1024:
        return 1
    cpus = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    with suppress(AttributeError, OSError):
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    with suppress(OSError, ValueError):
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        cpus = min(cpus, max(1, int(quota) // int(period)))
    memory_slots = available_memory() // max(128 << 20, largest * 12)
    return max(1, min(cpus, len(paths), memory_slots, 8))


def source_plans(paths, plan, *, ordered=False):
    """Bound both submitted tasks and retained results. No pool for small scans."""
    count = scan_workers(paths)
    if count == 1:
        for path in paths:
            yield plan(path)
        return
    remaining = iter(paths)
    with ThreadPoolExecutor(max_workers=count, thread_name_prefix="book-scan") as pool:
        pending = {}
        try:
            while True:
                while len(pending) < count:
                    path = next(remaining, None)
                    if path is None:
                        break
                    pending[pool.submit(plan, path)] = path
                if not pending:
                    return
                if ordered:
                    completed = next(iter(pending))
                else:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    completed = next(item for item in pending if item in done)
                del pending[completed]
                yield completed.result()
        finally:
            for future in pending:
                future.cancel()
