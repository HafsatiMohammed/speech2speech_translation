"""Unbounded FIFO queues that can say how full and how stale they are.

The queues between workers are unbounded on purpose (docs/adr/0003): raw
speech, committed text and committed audio must never be dropped, and a
producer must never block on a slow consumer (the capture callback cannot
block at all). The price is that a stage that cannot keep up turns into
growing lag and memory instead of an error. So every queue is observable:
depth, age of its oldest item, and the bytes of audio it holds. Telemetry
samples these and the GUI shows them.

`queue.Queue` already serializes `_put`/`_get` under its own mutex, so the
bookkeeping added here needs no lock of its own.
"""

from __future__ import annotations

import queue
import time
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class QueueStats:
    name: str
    depth: int
    oldest_age_s: float
    bytes: int
    total_put: int
    max_depth: int


class MonitoredQueue(queue.Queue):
    def __init__(self, name: str, clock=time.monotonic) -> None:
        super().__init__(maxsize=0)
        self.name = name
        self._clock = clock
        self._enqueued_at: deque[float] = deque()
        self._bytes = 0
        self._total_put = 0
        self._max_depth = 0

    # Called by Queue.put/get with self.mutex held.
    def _put(self, item: Any) -> None:
        super()._put(item)
        self._enqueued_at.append(self._clock())
        self._bytes += getattr(item, "nbytes", 0)
        self._total_put += 1
        self._max_depth = max(self._max_depth, len(self.queue))

    def _get(self) -> Any:
        item = super()._get()
        self._enqueued_at.popleft()
        self._bytes -= getattr(item, "nbytes", 0)
        return item

    def get_with_wait(self, timeout: float | None = None) -> tuple[Any, float]:
        """Blocking get that also returns how long the item waited in the queue (seconds).

        timeout=None blocks until an item arrives (no polling). A timeout is used
        only by workers with a deadline to meet; queue.Empty is raised when it expires.
        """
        with self.not_empty:
            if timeout is None:
                while not self._qsize():
                    self.not_empty.wait()
            else:
                deadline = self._clock() + max(0.0, timeout)
                while not self._qsize():
                    remaining = deadline - self._clock()
                    if remaining <= 0:
                        raise queue.Empty
                    self.not_empty.wait(remaining)
            enqueued = self._enqueued_at[0]
            item = self._get()
            self.not_full.notify()
            return item, self._clock() - enqueued

    def drain_nowait(self) -> list[Any]:
        """Everything currently queued, in order, without blocking."""
        items = []
        with self.mutex:
            while self._qsize():
                items.append(self._get())
        return items

    def stats(self) -> QueueStats:
        with self.mutex:
            now = self._clock()
            oldest = now - self._enqueued_at[0] if self._enqueued_at else 0.0
            return QueueStats(
                self.name, len(self.queue), oldest, self._bytes, self._total_put, self._max_depth
            )
