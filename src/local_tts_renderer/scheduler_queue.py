"""Stable indexed dispatch. Heap entries hold tickets, never job objects."""
from collections import defaultdict
from functools import lru_cache
from heapq import heappush, heappop
from itertools import count

from .defaults import SHORT_SECTION_KEYWORDS

CPU = 'CPUExecutionProvider'


@lru_cache(maxsize=4096)
def is_short_section_title(title: str) -> bool:
    normalized = title.strip().lower()
    return any(keyword in normalized for keyword in SHORT_SECTION_KEYWORDS)


def job_key(job):
    return job.estimated_chunks, job.estimated_chars, job.chapter_index


def unrestricted(job, limit, policy="allow"):
    if policy == "budget" and job.segment_count > 1:
        return False
    return is_short_section_title(job.chapter_title) or (
        job.segment_count > 1 and (job.output_part_minutes is not None or job.estimated_chars <= limit))


class PendingJobs:
    def __init__(self, jobs, cpu_max_chars, gpu_short_first, policy="allow"):
        if policy not in ("allow", "budget"):
            raise ValueError(f"Unknown CPU segment policy: {policy}")
        self.policy = policy
        self.limit = cpu_max_chars
        self.short_first = gpu_short_first
        self._next = count()
        self._jobs = {}
        self._heaps = defaultdict(list)
        self.planning = False
        for job in jobs:
            self.append(job)

    def __len__(self):
        return len(self._jobs)

    def append(self, job):
        ticket = next(self._next)
        self._jobs[ticket] = job
        key = job_key(job)
        entry = key, ticket
        if job.require_gpu and job.preferred_provider in (None, CPU):
            del self._jobs[ticket]
            raise ValueError("GPU-only jobs require an accelerator provider")
        if not job.require_gpu:
            heappush(self._heaps['fallback'], entry)
        if job.preferred_provider == CPU:
            heappush(self._heaps['preferred'], entry)
            return
        gpu_key = key if self.short_first else tuple(-value for value in key)
        heappush(self._heaps[('gpu', job.preferred_provider)], (gpu_key, ticket))
        if job.preferred_provider is None:
            if unrestricted(job, self.limit, self.policy):
                heappush(self._heaps['ready'], entry)
            elif job.estimated_chars <= self.limit:
                heappush(self._heaps['limited'], entry)

    def pop(self, ticket):
        try:
            job = self._jobs.pop(ticket)
        except KeyError:
            # Match the previous list API for an empty queue or an expired selection.
            raise IndexError("job ticket is no longer pending") from None
        if not self._jobs:
            self._heaps.clear()
        return job

    def _peek(self, bucket):
        heap = self._heaps[bucket]
        while heap and heap[0][1] not in self._jobs:
            heappop(heap)
        return heap[0] if heap else None

    def required_chunks(self):
        head = self._peek('limited')
        return head[0][0] if head else None

    def select(self, provider, budget, gpu_active):
        if provider != CPU:
            candidates = (self._peek(('gpu', None)), self._peek(('gpu', provider)))
        else:
            preferred = self._peek('preferred')
            if preferred:
                return preferred[1]
            limited = self._peek('limited')
            candidates = (self._peek('ready'), limited if limited and limited[0][0] <= budget else None)
        chosen = min((entry for entry in candidates if entry), default=None)
        if not chosen and provider == CPU and not gpu_active:
            chosen = self._peek('fallback')
        return chosen[1] if chosen else None


def select_list(jobs, provider, budget, gpu_active, limit, short_first, policy="allow"):
    """Compatibility for callers passing a list and expecting a list index."""
    if provider != CPU:
        eligible = (i for i, j in enumerate(jobs) if j.preferred_provider in (None, provider))
        return (min if short_first else max)(eligible, key=lambda i: job_key(jobs[i]), default=None)

    def priority(index):
        job = jobs[index]
        if job.preferred_provider == CPU:
            rank = 0
        elif job.preferred_provider is None and (unrestricted(job, limit, policy) or
                (job.estimated_chars <= limit and job.estimated_chunks <= budget)):
            rank = 1
        else:
            rank = 2
        return rank, job_key(job)

    choice = min((i for i, j in enumerate(jobs) if not j.require_gpu), key=priority, default=None)
    if choice is None:
        return None
    return None if gpu_active and priority(choice)[0] == 2 else choice
