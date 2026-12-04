"""When committed source text is translated for good.

The translators behind the port are batch models: text in, text out, no
prefix-to-prefix decoding. So "simultaneous" translation here is honest
retranslation-and-commit, not native simultaneous MT:

- Committed ASR words accumulate as *pending source*.
- Every time it grows, the worker may translate it provisionally (shown in the
  GUI, never spoken). Successive provisional translations feed the stability signal.
- This policy picks a *commit unit*: a leading run of pending words that is
  translated once more, alone (with earlier committed pairs as context when the
  backend supports it), and that translation becomes immutable target text.

A commit unit ends at a linguistic boundary whenever possible, because a batch
model translating half a clause produces a translation the next half cannot
repair, and committed speech cannot be taken back.

Policies
--------
- `BoundaryPolicy` (default): commit at sentence ends, at clause punctuation
  (if enabled) once min_words are pending, at VAD pauses. If nothing like that
  comes, a deadline triggers *reconsideration*: commit only if the
  provisional translations have stopped changing (target-prefix stability),
  else wait, up to a hard deadline that bounds lag unconditionally.
- `EndpointTranslationPolicy`: commit only at pauses and EOS. Quality ceiling.
- `WaitKPolicy`: keep the last k source words as look-ahead and commit the
  rest at every opportunity. A segment-level approximation of wait-k (the
  model is not trained prefix-to-prefix), so expect it to suffer on language
  pairs with strong reordering: the verb it needs may be among the k words held back.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from s2st.streaming.config import MTCommitConfig
from s2st.streaming.policies.asr import normalize_word
from s2st.streaming.text import ends_clause, ends_sentence


@dataclass(frozen=True, slots=True)
class MTState:
    pending: tuple[str, ...]  # pending source units, oldest first
    oldest_age_s: float  # how long the first pending unit has waited (monotonic)
    utterance_end: bool  # the latest ASR commit closed a segment at a real pause
    end_of_stream: bool
    translations: tuple[str, ...] = ()
    """Provisional translations of the pending source, oldest first (may be empty)."""


@dataclass(frozen=True, slots=True)
class MTDecision:
    commit: int  # number of leading pending units to translate and commit now (0 = wait)
    reason: str
    details: dict = field(default_factory=dict)


class TranslationPolicy(Protocol):
    name: str

    def decide(self, state: MTState) -> MTDecision: ...


def stable_count(translations: Sequence[str]) -> int:
    """How many of the latest translations grew append-only from the one before.

    t_{i-1} minus its last word must be a prefix of t_i. 1 means only the latest
    exists or the latest changed its past; k means k-1 stable transitions in a row.
    """
    if not translations:
        return 0
    count = 1
    for older, newer in zip(reversed(translations[:-1]), reversed(translations[1:]), strict=True):
        a = [normalize_word(w) for w in older.split()][:-1]
        b = [normalize_word(w) for w in newer.split()]
        if b[: len(a)] != a:
            break
        count += 1
    return count


def last_boundary(units: Sequence[str], min_units: int, clauses: bool) -> int:
    """Length of the longest prefix ending at a boundary (0 if none qualifies)."""
    for i in range(len(units) - 1, -1, -1):
        if ends_sentence(units[i]):
            return i + 1
        if clauses and ends_clause(units[i]) and i + 1 >= min_units:
            return i + 1
    return 0


class BoundaryPolicy:
    name = "boundary"

    def __init__(self, cfg: MTCommitConfig) -> None:
        self.cfg = cfg

    def _cut(self, n: int) -> int:
        """A deadline cut is not a boundary: keep `deadline_lookahead` words back, so the
        committed part does not end on a dangling 'with the' and the next one has context."""
        keep = self.cfg.deadline_lookahead
        return n - keep if n - keep >= self.cfg.min_words else n

    def decide(self, state: MTState) -> MTDecision:
        n = len(state.pending)
        if n == 0:
            return MTDecision(0, "nothing pending")
        if state.end_of_stream:
            return MTDecision(n, "end of stream")
        if state.utterance_end:
            return MTDecision(n, "speaker paused")
        cut = last_boundary(state.pending, self.cfg.min_words, self.cfg.commit_on_comma)
        if cut:
            kind = "sentence end" if ends_sentence(state.pending[cut - 1]) else "clause end"
            return MTDecision(cut, kind)
        age_ms = state.oldest_age_s * 1000
        if age_ms >= self.cfg.hard_max_wait_ms:
            return MTDecision(self._cut(n), "hard deadline", {"age_ms": round(age_ms)})
        if age_ms >= self.cfg.max_wait_ms and n >= self.cfg.min_words:
            stable = (
                stable_count(state.translations)
                if state.translations
                else self.cfg.stable_translations
            )
            if stable >= self.cfg.stable_translations:
                return MTDecision(self._cut(n), "deadline, translation stable", {"stable": stable})
            return MTDecision(
                0, "deadline reached but translation still changing", {"stable": stable}
            )
        return MTDecision(0, "waiting for a boundary", {"pending": n, "age_ms": round(age_ms)})


class EndpointTranslationPolicy:
    name = "endpoint"

    def __init__(self, cfg: MTCommitConfig) -> None:
        self.cfg = cfg

    def decide(self, state: MTState) -> MTDecision:
        n = len(state.pending)
        if n and (state.utterance_end or state.end_of_stream):
            return MTDecision(n, "speaker paused" if state.utterance_end else "end of stream")
        if n and state.oldest_age_s * 1000 >= self.cfg.hard_max_wait_ms:
            return MTDecision(n, "hard deadline")
        return MTDecision(0, "waiting for a pause")


class WaitKPolicy:
    name = "wait_k"

    def __init__(self, cfg: MTCommitConfig) -> None:
        self.cfg = cfg
        self.boundary = BoundaryPolicy(cfg)

    def decide(self, state: MTState) -> MTDecision:
        first = self.boundary.decide(state)
        if first.commit:
            return first
        n = len(state.pending)
        ready = n - self.cfg.wait_k
        if ready >= self.cfg.min_words:
            return MTDecision(ready, f"wait-{self.cfg.wait_k}", {"lookahead": self.cfg.wait_k})
        return MTDecision(0, f"wait-{self.cfg.wait_k}: {n} pending")


def make_translation_policy(cfg: MTCommitConfig) -> TranslationPolicy:
    return {
        "boundary": BoundaryPolicy,
        "endpoint": EndpointTranslationPolicy,
        "wait_k": WaitKPolicy,
    }[cfg.policy](cfg)


def remove_overlap(previous: str, new: str, max_ngram: int = 6) -> tuple[str, int]:
    """If `new` starts by repeating the end of `previous`, drop the repeat.

    Committed target text is immutable. A translator given context sometimes
    re-translates the end of it; speaking that again would duplicate speech.
    Returns (cleaned text, number of words removed). Only n-grams of 2+ words
    count, so a legitimately repeated single word survives.
    """
    prev = previous.split()
    words = new.split()
    for k in range(min(max_ngram, len(prev), len(words)), 1, -1):
        if [normalize_word(w) for w in prev[-k:]] == [normalize_word(w) for w in words[:k]]:
            return " ".join(words[k:]), k
    return new, 0
