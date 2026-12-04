"""Observability for concurrent stages: events, milestones, series, queue samples.

`timing.Trace` measures one thread doing one thing after another; summing its
spans is the total time. Here five threads overlap, so summing inference
durations says nothing about what the listener waits for. Latency is therefore
always measured as the difference of two monotonic *instants* on the path of
one piece of content, never as a sum of durations:

    source word spoken (capture wall time of its audio)  ->  its translation starts playing

The bridge between the two clocks is the capture anchor: the monotonic time at
which audio time 0 was captured. With a microphone or the real-time simulator
audio time advances with the wall clock, so wall(audio_t) = anchor + audio_t.
With a faster-than-real-time replay that is false, and the latency numbers that
need it are reported as None rather than as wrong numbers.
"""

from __future__ import annotations

import json
import logging
import resource
import sys
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import IO, Any

import numpy as np

from s2st.streaming.messages import Event, Stage
from s2st.streaming.queues import QueueStats

logger = logging.getLogger("s2st.streaming")

Subscriber = Callable[[Event], None]


class EventBus:
    """Synchronous fan-out. Subscribers run on the publishing worker's thread: keep them cheap."""

    def __init__(self) -> None:
        self._subscribers: list[Subscriber] = []
        self._lock = threading.Lock()

    def subscribe(self, fn: Subscriber) -> Callable[[], None]:
        with self._lock:
            self._subscribers = [*self._subscribers, fn]

        def unsubscribe() -> None:
            with self._lock:
                self._subscribers = [s for s in self._subscribers if s is not fn]

        return unsubscribe

    def publish(self, event: Event) -> None:
        for fn in self._subscribers:  # copy-on-write list: no lock needed to iterate
            try:
                fn(event)
            except Exception:  # an observer must never take a worker down
                logger.exception("event subscriber failed on %s", event.kind)


def percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def _summary(values: list[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "mean": float(np.mean(values)) if values else None,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
    }


def rss_mb() -> float:
    """Current resident memory in MB (psutil if installed, else the peak from getrusage)."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if sys.platform == "darwin" else peak / 1024


class Telemetry:
    """Thread-safe recorder for one session."""

    MILESTONES = (
        "first_speech_onset",
        "first_partial_transcript",
        "first_committed_transcript",
        "first_translation",
        "first_synthesized_audio",
        "first_playback",
    )

    def __init__(self, realtime: bool, clock: Callable[[], float] = time.monotonic) -> None:
        self.realtime = realtime
        self._clock = clock
        self._lock = threading.Lock()
        self.started_s = clock()
        self.ended_s: float | None = None
        self.anchor_s: float | None = None  # monotonic time of audio time 0
        self.milestones: dict[str, float] = {}
        self.series: dict[str, list[float]] = defaultdict(list)
        self.counters: dict[str, float] = defaultdict(float)
        self.queue_samples: dict[str, deque[QueueStats]] = defaultdict(lambda: deque(maxlen=600))
        self.queue_max: dict[str, dict[str, float]] = defaultdict(
            lambda: {"depth": 0, "age_s": 0.0, "bytes": 0}
        )
        self.playback_buffer_s: deque[float] = deque(maxlen=600)
        self.memory_mb: list[float] = []

    # -- clocks ---------------------------------------------------------------------------

    def set_anchor(self, anchor_s: float) -> None:
        with self._lock:
            if self.anchor_s is None:
                self.anchor_s = anchor_s

    def wall_of_audio(self, audio_s: float | None) -> float | None:
        """Monotonic time at which audio time `audio_s` was captured (real-time sources only)."""
        if audio_s is None or self.anchor_s is None or not self.realtime:
            return None
        return self.anchor_s + audio_s

    # -- recording ------------------------------------------------------------------------

    def mark(self, name: str, at_s: float | None = None) -> None:
        """Record a milestone once (the first occurrence wins)."""
        with self._lock:
            self.milestones.setdefault(name, self._clock() if at_s is None else at_s)

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            self.series[name].append(float(value))

    def count(self, name: str, n: float = 1) -> None:
        with self._lock:
            self.counters[name] += n

    def sample(self, queues: list[QueueStats], playback_buffer_s: float | None) -> None:
        with self._lock:
            for q in queues:
                self.queue_samples[q.name].append(q)
                m = self.queue_max[q.name]
                m["depth"] = max(m["depth"], q.depth)
                m["age_s"] = max(m["age_s"], q.oldest_age_s)
                m["bytes"] = max(m["bytes"], q.bytes)
            if playback_buffer_s is not None:
                self.playback_buffer_s.append(playback_buffer_s)
            if len(self.memory_mb) < 100_000:
                self.memory_mb.append(rss_mb())

    def finish(self) -> None:
        with self._lock:
            self.ended_s = self._clock()

    # -- reading --------------------------------------------------------------------------

    def latest_queues(self) -> dict[str, QueueStats]:
        with self._lock:
            return {name: s[-1] for name, s in self.queue_samples.items() if s}

    def snapshot(self) -> dict[str, Any]:
        """Small, cheap view for the GUI."""
        with self._lock:
            lag = self.series.get("source_to_playback_s", [])
            return {
                "lag_last_s": lag[-1] if lag else None,
                "lag_p50_s": percentile(lag, 50),
                "asr_last_s": (self.series.get("asr_inference_s") or [None])[-1],
                "mt_last_s": (self.series.get("mt_inference_s") or [None])[-1],
                "tts_last_s": (self.series.get("tts_inference_s") or [None])[-1],
                "asr_interval_s": (self.series.get("asr_interval_s") or [None])[-1],
                "underruns": int(self.counters.get("playback_underruns", 0)),
                "playback_buffer_s": self.playback_buffer_s[-1] if self.playback_buffer_s else 0.0,
                "memory_mb": self.memory_mb[-1] if self.memory_mb else None,
                "queues": {name: s[-1] for name, s in self.queue_samples.items() if s},
            }

    def summary(self) -> dict[str, Any]:
        with self._lock:
            end = self.ended_s or self._clock()
            wall = end - self.started_s
            onset = self.milestones.get("first_speech_onset_audio_wall")
            firsts = {}
            for name in self.MILESTONES[1:]:
                at = self.milestones.get(name)
                firsts[f"{name}_after_onset_s"] = (
                    at - onset if at is not None and onset is not None else None
                )
            audio_in = self.counters.get("audio_in_s", 0.0)
            series = {name: _summary(values) for name, values in sorted(self.series.items())}
            asr_busy = sum(self.series.get("asr_inference_s", []))
            mt_busy = sum(self.series.get("mt_inference_s", []))
            tts_busy = sum(self.series.get("tts_inference_s", []))
            tts_out = self.counters.get("tts_audio_out_s", 0.0)
            return {
                "realtime": self.realtime,
                "wall_s": wall,
                "audio_in_s": audio_in,
                "milestones_after_first_onset": firsts,
                "series": series,
                "counters": dict(self.counters),
                "rtf": {
                    # Busy time per second of input audio (ASR, MT) or of produced audio (TTS).
                    "asr": asr_busy / audio_in if audio_in else None,
                    "translate": mt_busy / audio_in if audio_in else None,
                    "tts": tts_busy / tts_out if tts_out else None,
                },
                "utilization": {
                    "asr": asr_busy / wall if wall else None,
                    "translate": mt_busy / wall if wall else None,
                    "tts": tts_busy / wall if wall else None,
                },
                "throughput": {
                    "audio_in_s_per_s": audio_in / wall if wall else None,
                    "source_words_per_s": self.counters.get("asr_committed_words", 0) / wall
                    if wall
                    else None,
                },
                "queues_max": {k: dict(v) for k, v in self.queue_max.items()},
                "playback_buffer_max_s": max(self.playback_buffer_s, default=0.0),
                "memory_mb_max": max(self.memory_mb, default=None),
            }


class DecisionLog:
    """Commit decisions and other debug events: a bounded ring for the GUI, optional JSONL file."""

    def __init__(self, maxlen: int = 500, sink: IO[str] | None = None) -> None:
        self.ring: deque[Event] = deque(maxlen=maxlen)
        self._sink = sink
        self._lock = threading.Lock()

    def __call__(self, event: Event) -> None:
        if event.kind in ("level",):
            return
        with self._lock:
            self.ring.append(event)
            if self._sink is not None:
                record = {
                    "t": round(event.at_s, 4),
                    "kind": event.kind,
                    "stage": event.stage.value,
                    "stream": event.stream_id,
                    **{k: _jsonable(v) for k, v in event.data.items()},
                }
                self._sink.write(json.dumps(record, ensure_ascii=False) + "\n")


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, Stage):
        return value.value
    return str(value)
