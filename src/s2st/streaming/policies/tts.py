"""How committed target text is cut into phrases for synthesis.

A TTS model given one word at a time sounds like a ransom note: no prosody,
a gap after every word. Given a whole paragraph it starts speaking late. The
phrase is the compromise: synthesize at punctuation, or at the end of a
translated segment, once a phrase has min_words; cut long runs at max_words
(at their last comma if any); never let a phrase's first word wait longer
than max_wait. A pause by the speaker flushes everything, so the end of an
utterance is never held back.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from s2st.streaming.config import TTSConfig
from s2st.streaming.text import ends_clause, ends_sentence


@dataclass(frozen=True, slots=True)
class TTSState:
    pending: tuple[str, ...]  # committed target units not yet synthesized
    oldest_age_s: float
    utterance_end: bool
    end_of_stream: bool
    commit_ends: tuple[bool, ...] = ()
    """Per unit: True if it ends a translation commit (a unit the translator produced whole)."""


@dataclass(frozen=True, slots=True)
class TTSDecision:
    synthesize: int  # number of leading units to synthesize now (0 = wait)
    reason: str


class PhrasePolicy:
    name = "phrase"

    def __init__(self, cfg: TTSConfig, unit_scale: int = 1) -> None:
        """unit_scale: units per word; 3 for unspaced scripts, where a unit is a character."""
        self.cfg = cfg
        self.min_units = cfg.min_words * unit_scale
        self.max_units = cfg.max_words * unit_scale

    def decide(self, state: TTSState) -> TTSDecision:
        units: Sequence[str] = state.pending
        n = len(units)
        if n == 0:
            return TTSDecision(0, "nothing pending")
        if state.end_of_stream or state.utterance_end:
            return TTSDecision(n, "end of stream" if state.end_of_stream else "speaker paused")
        ends = state.commit_ends or (False,) * n
        for i in range(n - 1, -1, -1):
            if i + 1 < self.min_units:
                break
            if ends_sentence(units[i]) or ends_clause(units[i]):
                return TTSDecision(i + 1, "phrase boundary")
            if ends[i]:
                return TTSDecision(i + 1, "end of a translated segment")
        if n >= self.max_units:
            for i in range(self.max_units - 1, max(self.min_units - 2, -1), -1):
                if ends_clause(units[i]):
                    return TTSDecision(i + 1, "long phrase, cut at comma")
            return TTSDecision(self.max_units, "long phrase, cut at max_words")
        if state.oldest_age_s * 1000 >= self.cfg.max_wait_ms:
            return TTSDecision(n, "phrase deadline")
        return TTSDecision(0, "waiting for a phrase")
