"""Streaming recognition on top of a batch ASR: rolling window + commitment policy.

No backend in this repo decodes incrementally behind the ASR port (Parakeet's
`stream=True` in mlx-audio re-decodes overlapping chunks of a file it already
has), so streaming is built the whisper_streaming way: keep a buffer of the
current segment's audio, re-transcribe it periodically, and let a
`CommitmentPolicy` decide which leading words have become stable.

This class is single-threaded and does no queueing; the ASR worker owns one
and drives it. Tests drive it directly.

Two alignment modes, chosen by what the backend can do:

- *timestamped* (the backend implements `WordTimestampASR`): every word has an
  audio time. Words that end before the committed frontier are dropped from a
  new hypothesis, plus an n-gram check against the last committed words for
  boundary words. The buffer can then be trimmed at a committed word, keeping
  `keep_context_s` of committed audio as acoustic context.
- *counted* (plain `ASR`): times are estimated, so they cannot be trusted for
  alignment. The buffer always starts at the segment start and the first k
  words of every hypothesis are the k already committed ones. The buffer is
  bounded by the VAD's forced split (max_segment_s), where all text is committed.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from s2st.audio import resample
from s2st.ports import ASR, WordTimestampASR
from s2st.streaming.config import ASRCommitConfig
from s2st.streaming.messages import EndpointReason, TimedWord
from s2st.streaming.policies.asr import (
    CommitDecision,
    CommitmentPolicy,
    HypothesisState,
    common_prefix_length,
    ends_sentence,
    normalize_word,
)
from s2st.streaming.text import is_unspaced, split_units
from s2st.types import Audio

_MAX_HISTORY = 12


def estimate_word_times(
    text: str, start_s: float, end_s: float, language: str | None = None
) -> tuple[TimedWord, ...]:
    """Spread units over [start, end] in proportion to their length. Display/latency only."""
    words = split_units(text, language)
    if not words:
        return ()
    weights = np.array([len(w) + 1 for w in words], dtype=np.float64)
    edges = start_s + (end_s - start_s) * np.concatenate(
        [[0.0], np.cumsum(weights) / weights.sum()]
    )
    return tuple(
        TimedWord(w, float(a), float(b))
        for w, a, b in zip(words, edges[:-1], edges[1:], strict=True)
    )


@dataclass(frozen=True, slots=True)
class Hypothesis:
    words: tuple[TimedWord, ...]  # absolute (session audio time), committed words included
    at_s: float  # monotonic time it was produced


@dataclass(frozen=True, slots=True)
class RecognitionStep:
    """What one inference (or finalize) produced."""

    decision: CommitDecision
    hypothesis: tuple[TimedWord, ...]  # uncommitted part of the newest hypothesis, before commit
    inference_s: float  # 0 when finalize reused the last hypothesis
    buffer_s: float
    ran_inference: bool


class StreamingRecognizer:
    def __init__(
        self,
        asr: ASR,
        cfg: ASRCommitConfig,
        policy: CommitmentPolicy,
        language: str | None,
        sample_rate: int = 16_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.asr = asr
        self.cfg = cfg
        self.policy = policy
        self.language = language
        self.sample_rate = sample_rate
        self._clock = clock
        self.timestamped = isinstance(asr, WordTimestampASR)
        self.committed: list[TimedWord] = []  # every word committed this session, in order
        self.detected_language: str | None = None
        self._reset_buffer(0.0)

    # -- segment lifecycle ----------------------------------------------------------------

    def _reset_buffer(self, start_s: float) -> None:
        self._chunks: list[np.ndarray] = []
        self._buffer_len = 0
        self.buffer_start_s = start_s
        self._committed_in_buffer = 0  # counted mode: words of this buffer already committed
        self._history: list[Hypothesis] = []
        self._audio_at_last_run = 0

    def start_segment(self, audio_start_s: float, continuation: bool) -> None:
        if continuation and self.timestamped and self.cfg.keep_context_s > 0 and self._buffer_len:
            self._trim_to(self.buffer_end_s - self.cfg.keep_context_s)
            self._history = []
            self._audio_at_last_run = self._buffer_len
        else:
            self._reset_buffer(audio_start_s)

    def append(self, samples: np.ndarray, audio_start_s: float) -> None:
        if not self._chunks and self._buffer_len == 0:
            self.buffer_start_s = audio_start_s
        self._chunks.append(samples)
        self._buffer_len += len(samples)

    @property
    def buffer_s(self) -> float:
        return self._buffer_len / self.sample_rate

    @property
    def buffer_end_s(self) -> float:
        return self.buffer_start_s + self.buffer_s

    @property
    def new_audio_s(self) -> float:
        return (self._buffer_len - self._audio_at_last_run) / self.sample_rate

    @property
    def committed_end_s(self) -> float:
        return self.committed[-1].end_s if self.committed else 0.0

    # -- recognition ----------------------------------------------------------------------

    def _samples(self) -> np.ndarray:
        if len(self._chunks) > 1:
            self._chunks = [np.concatenate(self._chunks)]
        return self._chunks[0] if self._chunks else np.zeros(0, dtype=np.float32)

    def _transcribe(self) -> tuple[TimedWord, ...]:
        audio = Audio(np.ascontiguousarray(self._samples(), dtype=np.float32), self.sample_rate)
        if self.asr.sample_rate != self.sample_rate:
            audio = resample(audio, self.asr.sample_rate)
        offset = self.buffer_start_s
        if self.timestamped:
            words, language = self.asr.transcribe_words(audio, language=self.language)
            self.detected_language = language
            out: list[TimedWord] = []
            for w in words:
                if not w.text.strip():
                    continue
                if is_unspaced(self.language or language):  # a "word" may be a whole phrase
                    out.extend(
                        estimate_word_times(w.text, w.start_s + offset, w.end_s + offset, "ja")
                    )
                else:
                    out.append(TimedWord(w.text.strip(), w.start_s + offset, w.end_s + offset))
            return tuple(out)
        transcript = self.asr.transcribe(audio, language=self.language)
        self.detected_language = transcript.language
        return estimate_word_times(
            transcript.text, offset, offset + self.buffer_s, self.language or transcript.language
        )

    def _uncommitted(self, words: tuple[TimedWord, ...]) -> tuple[TimedWord, ...]:
        """The part of a hypothesis that is not already committed."""
        if not self.timestamped:
            return words[self._committed_in_buffer :]
        frontier = self.committed_end_s
        # Drop words that are mostly before the frontier (their midpoint is).
        rest = [w for w in words if (w.start_s + w.end_s) / 2 > frontier - 1e-6]
        # Boundary words whose timestamps moved: drop an n-gram that repeats the committed tail.
        tail = [normalize_word(w.text) for w in self.committed[-5:]]
        for k in range(min(5, len(tail), len(rest)), 0, -1):
            if [normalize_word(w.text) for w in rest[:k]] == tail[-k:]:
                if rest[k - 1].start_s < frontier + 1.0:  # only near the frontier
                    rest = rest[k:]
                break
        return tuple(rest)

    def _first_seen(self, current: tuple[TimedWord, ...]) -> tuple[float, ...]:
        """Monotonic time each current word was first proposed at the same position."""
        if not self._history:
            return ()
        views = [self._uncommitted(h.words) for h in self._history]
        times = [h.at_s for h in self._history]
        out = []
        for i in range(len(current)):
            seen = times[-1]
            for j in range(len(views) - 2, -1, -1):
                if common_prefix_length([views[j], current]) > i:
                    seen = times[j]
                else:
                    break
            out.append(seen)
        return tuple(out)

    def _decision(self, endpoint: EndpointReason | None) -> CommitDecision:
        views = tuple(self._uncommitted(h.words) for h in self._history[-5:])
        current = views[-1] if views else ()
        state = HypothesisState(
            hypotheses=views,
            first_seen_s=self._first_seen(current),
            buffer_end_s=self.buffer_end_s,
            now_s=self._clock(),
            endpoint=endpoint,
        )
        decision = self.policy.decide(state)
        if decision.commit != current[: len(decision.commit)]:
            raise RuntimeError(f"policy {self.policy.name} committed a non-prefix: {decision}")
        return decision

    def _decide(self, endpoint: EndpointReason | None) -> CommitDecision:
        decision = self._decision(endpoint)
        self._apply(decision.commit)
        return decision

    def _apply(self, words: tuple[TimedWord, ...]) -> None:
        if not words:
            return
        # Monotonic audio time: a committed word never starts before the previous one ended.
        fixed = []
        last_end = self.committed_end_s
        for w in words:
            start = max(w.start_s, last_end)
            end = max(w.end_s, start)
            fixed.append(TimedWord(w.text, start, end))
            last_end = end
        self.committed.extend(fixed)
        self._committed_in_buffer += len(fixed)
        if self.timestamped and self.buffer_s > self.cfg.buffer_trim_s:
            self._trim_at_commit()

    def _trim_at_commit(self) -> None:
        """Cut the buffer at a committed word (a sentence end if one is recent), keep context."""
        cut = self.committed_end_s
        for w in reversed(self.committed[-30:]):
            if w.end_s <= self.buffer_start_s:
                break
            if ends_sentence(w.text):
                cut = w.end_s
                break
        self._trim_to(cut - self.cfg.keep_context_s)
        self._history = self._history[-1:]

    def _trim_to(self, new_start_s: float) -> None:
        drop = int(round((new_start_s - self.buffer_start_s) * self.sample_rate))
        drop = max(0, min(drop, self._buffer_len))
        if drop == 0:
            return
        samples = self._samples()[drop:]
        self._chunks = [samples]
        self._buffer_len = len(samples)
        self.buffer_start_s += drop / self.sample_rate
        self._audio_at_last_run = max(0, self._audio_at_last_run - drop)

    def step(self) -> RecognitionStep:
        """Run ASR on the buffer and apply the commitment policy."""
        started = self._clock()
        self._audio_at_last_run = self._buffer_len
        words = self._transcribe()
        cost = self._clock() - started
        self._history.append(Hypothesis(words, self._clock()))
        del self._history[:-_MAX_HISTORY]
        hypothesis = self._uncommitted(words)
        decision = self._decide(None)
        return RecognitionStep(decision, hypothesis, cost, self.buffer_s, True)

    def _decode_if_new(self) -> tuple[float, bool]:
        """Decode the buffer unless the newest hypothesis already covers all of it."""
        if self._buffer_len and (self.new_audio_s > 0 or not self._history):
            started = self._clock()
            self._audio_at_last_run = self._buffer_len
            words = self._transcribe()
            cost = self._clock() - started
            self._history.append(Hypothesis(words, self._clock()))
            del self._history[:-_MAX_HISTORY]
            return cost, True
        return 0.0, False

    def speculate(self) -> RecognitionStep:
        """What `finalize(SILENCE)` would commit if the segment ended now; commits nothing.

        The decode it may run is kept as an ordinary hypothesis, so a finalize on
        the same buffer reuses it (no second inference) and commits exactly these
        words. Audio appended in between invalidates it the normal way.
        """
        cost, ran = self._decode_if_new()
        hypothesis = self._uncommitted(self._history[-1].words) if self._history else ()
        decision = self._decision(EndpointReason.SILENCE)
        return RecognitionStep(decision, hypothesis, cost, self.buffer_s, ran)

    def finalize(self, reason: EndpointReason) -> RecognitionStep:
        """Segment ended: decode whatever is new, commit everything left."""
        cost, ran = self._decode_if_new()
        hypothesis = self._uncommitted(self._history[-1].words) if self._history else ()
        decision = self._decide(reason)
        buffer_s = self.buffer_s
        if reason != EndpointReason.MAX_LENGTH or not self.timestamped:
            self._reset_buffer(self.buffer_end_s)
        return RecognitionStep(decision, hypothesis, cost, buffer_s, ran)
