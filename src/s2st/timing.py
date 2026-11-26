"""Minimal tracing: named spans on one clock.

This is the seed of the project's observability. It will grow (M2: spans that
cross tasks and carry audio-time as well as wall-time; M7: export to
OpenTelemetry), so keep every latency number in the project flowing through it
rather than through ad-hoc `time.time()` calls.

The clock is injected so tests can be deterministic. Time is a dependency.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Span:
    name: str
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class Trace:
    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._spans: list[Span] = []

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        start = self._clock()
        try:
            yield
        finally:
            self._spans.append(Span(name, start, self._clock()))

    @property
    def spans(self) -> tuple[Span, ...]:
        return tuple(self._spans)

    @property
    def total_s(self) -> float:
        if not self._spans:
            return 0.0
        return max(s.end_s for s in self._spans) - min(s.start_s for s in self._spans)

    def duration_s(self, name: str) -> float:
        return sum(s.duration_s for s in self._spans if s.name == name)
