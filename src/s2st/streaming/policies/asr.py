"""When to run ASR, and when recognized words become final.

Two separate decisions, two separate policies:

- `InferencePolicy.should_infer(state)`: is it worth running the model now?
  Cost-aware: the interval adapts to how long inference takes.
- `CommitmentPolicy.decide(state)`: given the hypotheses so far, which
  words are stable enough to send downstream, where nothing can take them back?

Both are pure: they look at a state value and return a decision value. No
model, no thread, no clock of their own; the ASR worker supplies all of it.

Commitment policies
-------------------
- `LocalAgreementPolicy` (Machacek et al. 2023, whisper_streaming): commit the
  longest common prefix of the last n hypotheses. Stable words tend to repeat;
  the unstable tail does not.
- `EndpointPolicy`: commit nothing until the VAD says the speaker paused.
  The quality ceiling of the streaming setup, and the latency floor of nothing.
- `HybridPolicy`: LocalAgreement first, then three refinements:
    * punctuation: a word that ends a sentence and was agreed is committed even
      below min_commit_words (sentence ends are good commit points);
    * deadline: a provisional word that has been seen in >= 2 hypotheses and is
      older than max_wait is reconsidered with agreement relaxed to 2, as long
      as it is not in the unstable tail. A deadline never commits a word seen
      only once: it triggers reconsideration, not blind commitment;
    * endpoint: at a VAD endpoint the final hypothesis is committed whole.
  Confidence is not used: no backend behind the ASR port exposes a calibrated
  per-word score. A policy that wanted it would need a new optional capability.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from s2st.streaming.config import ASRCommitConfig
from s2st.streaming.messages import EndpointReason, TimedWord
from s2st.streaming.text import ends_sentence

_STRIP = re.compile(r"[^\w]+", re.UNICODE)


def normalize_word(text: str) -> str:
    """Comparison key: case- and punctuation-insensitive. 'Hello,' == 'hello'."""
    return _STRIP.sub("", text).casefold()


def common_prefix_length(hypotheses: Sequence[Sequence[TimedWord]]) -> int:
    """Number of leading words all hypotheses agree on (normalized comparison)."""
    if not hypotheses:
        return 0
    n = min(len(h) for h in hypotheses)
    for i in range(n):
        key = normalize_word(hypotheses[0][i].text)
        if any(normalize_word(h[i].text) != key for h in hypotheses[1:]):
            return i
    return n


# --- Inference ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ASRState:
    """What the inference policy sees."""

    now_s: float  # monotonic
    last_inference_at_s: float | None  # when the last run *finished*
    last_inference_cost_s: float  # how long it took
    new_audio_s: float  # audio received since the last run started
    buffer_s: float  # audio currently in the ASR buffer
    backlog: int  # messages waiting in the input queue
    in_speech: bool


@dataclass(frozen=True, slots=True)
class InferenceDecision:
    run: bool
    interval_s: float
    reason: str


class InferencePolicy(Protocol):
    def should_infer(self, state: ASRState) -> InferenceDecision: ...


class AdaptiveIntervalPolicy:
    """Run every `interval`, where interval = clamp(cost / target_load, min, max).

    If one run takes 300 ms and target_load is 0.6, the next run waits 500 ms:
    ASR then occupies at most ~60 % of wall time and leaves room for MT and TTS
    on the same machine. A backlog in the input queue means the worker is
    behind real time, so it does not run at all until the backlog is absorbed
    (the worker drains the queue first: speculative runs on stale audio are
    coalesced into one run on all of it, but no audio is skipped).
    """

    def __init__(self, cfg: ASRCommitConfig) -> None:
        self.min_s = cfg.min_interval_ms / 1000
        self.max_s = cfg.max_interval_ms / 1000
        self.min_new_s = cfg.min_new_audio_ms / 1000
        self.target_load = cfg.target_load

    def interval(self, cost_s: float) -> float:
        return min(self.max_s, max(self.min_s, cost_s / self.target_load))

    def should_infer(self, state: ASRState) -> InferenceDecision:
        interval = self.interval(state.last_inference_cost_s)
        if not state.in_speech:
            return InferenceDecision(False, interval, "not in speech")
        if state.backlog > 0:
            return InferenceDecision(False, interval, f"backlog {state.backlog}: coalescing")
        if state.new_audio_s < self.min_new_s:
            return InferenceDecision(False, interval, "too little new audio")
        if state.last_inference_at_s is None:
            # First run of a segment: wait for the interval's worth of audio, not of wall time.
            run = state.new_audio_s >= interval
            return InferenceDecision(run, interval, "first hypothesis" if run else "warming up")
        waited = state.now_s - state.last_inference_at_s
        run = waited >= interval or state.new_audio_s >= interval
        return InferenceDecision(run, interval, "interval elapsed" if run else "waiting")


# --- Commitment ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HypothesisState:
    """What the commitment policy sees. All word lists exclude already committed words."""

    hypotheses: tuple[tuple[TimedWord, ...], ...]
    """Recent hypotheses for the uncommitted part, oldest first. The last is current."""
    first_seen_s: tuple[float, ...]
    """Monotonic time each word of the current hypothesis was first proposed (same length)."""
    buffer_end_s: float  # audio time of the end of the ASR buffer
    now_s: float  # monotonic
    endpoint: EndpointReason | None  # set when this is the final decode of a segment


@dataclass(frozen=True, slots=True)
class CommitDecision:
    commit: tuple[TimedWord, ...]
    """Words to commit now, a prefix of the current hypothesis."""
    pending: tuple[TimedWord, ...]
    """What stays provisional (the rest of the current hypothesis)."""
    reason: str
    details: dict = field(default_factory=dict)


class CommitmentPolicy(Protocol):
    name: str

    def decide(self, state: HypothesisState) -> CommitDecision: ...


def _split(current: tuple[TimedWord, ...], n: int, reason: str, **details) -> CommitDecision:
    return CommitDecision(current[:n], current[n:], reason, details)


def _tail_guard(words: Sequence[TimedWord], n: int, buffer_end_s: float, tail_s: float) -> int:
    """Shrink n so no committed word ends within tail_s of the buffer end."""
    if tail_s <= 0:
        return n
    while n > 0 and words[n - 1].end_s > buffer_end_s - tail_s:
        n -= 1
    return n


class LocalAgreementPolicy:
    name = "local_agreement"

    def __init__(self, cfg: ASRCommitConfig) -> None:
        self.n = cfg.agreement
        self.min_words = cfg.min_commit_words
        self.tail_s = cfg.unstable_tail_ms / 1000

    def decide(self, state: HypothesisState) -> CommitDecision:
        current = state.hypotheses[-1] if state.hypotheses else ()
        if state.endpoint is not None:
            return _split(current, len(current), f"endpoint:{state.endpoint.value}")
        if len(state.hypotheses) < self.n:
            return _split(current, 0, f"need {self.n} hypotheses, have {len(state.hypotheses)}")
        agreed = common_prefix_length(state.hypotheses[-self.n :])
        n = _tail_guard(current, agreed, state.buffer_end_s, self.tail_s)
        if n < self.min_words:
            return _split(current, 0, f"agreed {n} < min {self.min_words}", agreed=agreed)
        return _split(current, n, f"local_agreement-{self.n}", agreed=agreed)


class EndpointPolicy:
    name = "endpoint"

    def __init__(self, cfg: ASRCommitConfig | None = None) -> None:
        pass

    def decide(self, state: HypothesisState) -> CommitDecision:
        current = state.hypotheses[-1] if state.hypotheses else ()
        if state.endpoint is not None:
            return _split(current, len(current), f"endpoint:{state.endpoint.value}")
        return _split(current, 0, "waiting for endpoint")


class HybridPolicy:
    name = "hybrid"

    def __init__(self, cfg: ASRCommitConfig) -> None:
        self.la = LocalAgreementPolicy(cfg)
        self.n = cfg.agreement
        self.min_words = cfg.min_commit_words
        self.tail_s = cfg.unstable_tail_ms / 1000
        self.max_wait_s = cfg.max_wait_ms / 1000

    def decide(self, state: HypothesisState) -> CommitDecision:
        current = state.hypotheses[-1] if state.hypotheses else ()
        if state.endpoint is not None or not current:
            return self.la.decide(state)

        agreed = 0
        if len(state.hypotheses) >= self.n:
            agreed = common_prefix_length(state.hypotheses[-self.n :])
        agreed = _tail_guard(current, agreed, state.buffer_end_s, self.tail_s)

        # Deadline: relax agreement to 2 for words that have waited too long.
        reason = f"local_agreement-{self.n}"
        if self.n > 2 and len(state.hypotheses) >= 2 and state.first_seen_s:
            relaxed = common_prefix_length(state.hypotheses[-2:])
            relaxed = _tail_guard(current, relaxed, state.buffer_end_s, max(self.tail_s, 0.2))
            overdue = 0
            for i in range(relaxed):
                if state.now_s - state.first_seen_s[i] >= self.max_wait_s:
                    overdue = i + 1
            if overdue > agreed:
                agreed, reason = overdue, "deadline: relaxed to agreement-2"

        if agreed == 0:
            return _split(current, 0, "no agreement yet")
        if agreed >= self.min_words:
            return _split(current, agreed, reason, agreed=agreed)
        # Below min_words: commit anyway up to a sentence end, or when the oldest word is overdue.
        for i in range(agreed - 1, -1, -1):
            if ends_sentence(current[i].text):
                return _split(current, i + 1, "punctuation", agreed=agreed)
        if state.first_seen_s and state.now_s - state.first_seen_s[0] >= self.max_wait_s:
            return _split(current, agreed, "deadline: below min_words", agreed=agreed)
        return _split(current, 0, f"agreed {agreed} < min {self.min_words}", agreed=agreed)


def make_commitment_policy(cfg: ASRCommitConfig) -> CommitmentPolicy:
    return {
        "local_agreement": LocalAgreementPolicy,
        "hybrid": HybridPolicy,
        "endpoint": EndpointPolicy,
    }[cfg.policy](cfg)
