"""Streaming configuration and the three profiles.

Every number here is a starting point to be measured, not a known optimum.
docs/streaming_design.md explains each knob and what moves when you turn it.

Profiles change only the latency/stability trade-off. They never change which
models run: that is the pipeline config's job (configs/*.yaml).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VADConfig(_Strict):
    threshold: float = Field(0.5, ge=0.05, le=0.95)
    """Speech probability above which a frame counts as speech."""
    neg_threshold: float | None = None
    """Below this a frame counts as silence (hysteresis). None: threshold - 0.15."""
    min_speech_ms: int = Field(200, ge=0)
    """Speech shorter than this is a click or a cough, not an utterance."""
    end_of_speech_ms: int = Field(350, ge=32)
    """Silence that ends a segment. Shorter cuts natural pauses; longer delays commits."""
    pre_roll_ms: int = Field(300, ge=0)
    """Audio kept from before onset, so the first phoneme is not clipped."""
    trailing_pad_ms: int = Field(100, ge=0)
    """Silence kept after the last speech frame, so the last phoneme is not clipped."""
    max_segment_s: float = Field(15.0, ge=2.0)
    """A segment is split near this length, at the quietest recent frame."""
    split_search_s: float = Field(1.5, ge=0.0)
    """How far back from max_segment_s to look for that quietest frame."""
    agc: bool = True
    """Normalize the input level before VAD and ASR (streaming/frontend.py)."""
    agc_target_dbfs: float = Field(-26.0, ge=-40.0, le=-6.0)
    agc_max_gain_db: float = Field(30.0, ge=0.0, le=40.0)
    echo_threshold_boost: float = Field(0.0, ge=0.0, le=0.4)
    """Added to `threshold` while translated audio is playing (speaker mode). 0 = off."""

    @property
    def silence_threshold(self) -> float:
        return (
            self.neg_threshold
            if self.neg_threshold is not None
            else max(0.01, self.threshold - 0.15)
        )


class ASRCommitConfig(_Strict):
    policy: Literal["local_agreement", "hybrid", "endpoint"] = "hybrid"
    agreement: int = Field(2, ge=1, le=5)
    """LocalAgreement-n: a word is committed once n consecutive hypotheses agree on it."""
    min_interval_ms: int = Field(450, ge=50)
    """Do not run ASR more often than this while speech is ongoing."""
    max_interval_ms: int = Field(2000, ge=100)
    """Upper bound for the adaptive interval."""
    target_load: float = Field(0.6, gt=0.0, le=1.0)
    """Adaptive interval keeps inference busy at most this fraction of wall time."""
    min_new_audio_ms: int = Field(200, ge=0)
    """Skip inference unless at least this much new audio arrived since the last run."""
    unstable_tail_ms: int = Field(0, ge=0)
    """Never commit (before an endpoint) a word that ends this close to the buffer end."""
    min_commit_words: int = Field(1, ge=1)
    """Hold an agreed prefix until it has this many words (endpoint always flushes)."""
    max_wait_ms: int = Field(2500, ge=0)
    """Hybrid: a word provisional for longer than this is reconsidered (see policies.asr)."""
    buffer_trim_s: float = Field(10.0, ge=2.0)
    """Trim the ASR audio buffer once it is longer than this..."""
    keep_context_s: float = Field(1.0, ge=0.0)
    """...keeping this much already-committed audio as acoustic context."""

    @model_validator(mode="after")
    def _intervals(self) -> ASRCommitConfig:
        if self.max_interval_ms < self.min_interval_ms:
            raise ValueError("max_interval_ms must be >= min_interval_ms")
        return self


class MTCommitConfig(_Strict):
    policy: Literal["boundary", "endpoint", "wait_k"] = "boundary"
    min_words: int = Field(3, ge=1)
    """A clause boundary commits only once the pending source has this many words."""
    commit_on_comma: bool = True
    """Treat , ; : as clause boundaries (sentence ends . ? ! always are)."""
    max_wait_ms: int = Field(2500, ge=0)
    """Pending source older than this is committed at its best split point..."""
    stable_translations: int = Field(2, ge=1)
    """...but only once this many consecutive retranslations agree (else wait more)."""
    hard_max_wait_ms: int = Field(5000, ge=0)
    """...and unconditionally after this long. Bounded lag beats perfect segmentation."""
    deadline_lookahead: int = Field(2, ge=0)
    """A deadline commit leaves this many trailing words pending (no dangling 'with the')."""
    wait_k: int = Field(4, ge=1)
    """wait_k policy: commit when this many source words are pending (no boundary needed)."""
    retranslate: bool = True
    """Translate pending source provisionally (GUI only) every time it grows."""
    context_segments: int = Field(2, ge=0)
    """Committed (source, target) pairs given to a context-aware translator."""


class TTSConfig(_Strict):
    min_words: int = Field(3, ge=1)
    """Synthesize a phrase once it has this many words and ends at punctuation..."""
    max_words: int = Field(14, ge=1)
    """...or as soon as it has this many words (long phrase, cut at the last comma)."""
    max_wait_ms: int = Field(1200, ge=0)
    """...or once its first word has waited this long."""
    fade_ms: float = Field(5.0, ge=0.0)
    """Fade in/out at each synthesized chunk's edges, against clicks."""
    max_speedup: float = Field(1.25, ge=1.0, le=1.5)
    """Catch-up: play up to this much faster (pitch preserved) when behind. 1.0 = off."""
    speedup_after_s: float = Field(1.5, ge=0.0)
    """Start speeding up once this much audio is waiting to be played..."""
    speedup_full_s: float = Field(6.0, ge=0.5)
    """...and reach max_speedup at this much."""


class PlaybackConfig(_Strict):
    prebuffer_ms: int = Field(120, ge=0)
    """Audio buffered before playback starts (and restarts after it ran dry)."""
    block_ms: int = Field(20, ge=5)
    """Output device block size."""
    gap_ms: int = Field(60, ge=0)
    """Silence inserted between consecutive phrases: avoids words running into each other."""


class TurnConfig(_Strict):
    """Speculative turns: start translating (and synthesizing) the end of an utterance at a
    short pause, before knowing whether the speaker is done; play it only once the turn is
    confirmed, else discard it. docs/streaming_design.md, "Speculative turns"."""

    speculate: bool = False
    """Start ASR finalize, MT and (optionally) TTS of the pending tail at a short pause."""
    speculate_after_ms: int = Field(200, ge=32)
    """Pause that starts a speculative turn (and the one Smart Turn call of that pause).
    Must be shorter than vad.end_of_speech_ms, else it never comes first."""
    speculate_tts: bool = True
    """Also synthesize speculatively. Saves the most time; wastes the most on a miss."""
    smart_turn: bool = True
    """Ask the turn detector (Smart Turn v3) at that point, when one is loaded."""
    complete_threshold: float = Field(0.5, ge=0.0, le=1.0)
    """At or above: the turn is over, end the segment now (before end_of_speech_ms)."""
    incomplete_end_ms: int = Field(1000, ge=32)
    """Below the threshold: the speaker is mid-thought; the segment ends only after this
    much silence (instead of end_of_speech_ms), unless speech resumes first."""


class Profile(StrEnum):
    FAST = "fast"
    BALANCED = "balanced"
    QUALITY = "quality"


class StreamingConfig(_Strict):
    profile: Profile = Profile.BALANCED
    vad: VADConfig = VADConfig()
    asr: ASRCommitConfig = ASRCommitConfig()
    mt: MTCommitConfig = MTCommitConfig()
    tts: TTSConfig = TTSConfig()
    playback: PlaybackConfig = PlaybackConfig()
    turn: TurnConfig = TurnConfig()
    capture_block_ms: int = Field(32, ge=5)

    def with_overrides(self, overrides: dict[str, Any]) -> StreamingConfig:
        """Return a copy with dotted overrides applied: {"asr.agreement": 3}. Validated."""
        data = self.model_dump()
        for dotted, value in overrides.items():
            *parents, leaf = dotted.split(".")
            node = data
            for key in parents:
                if key not in node or not isinstance(node[key], dict):
                    raise KeyError(f"unknown streaming setting {dotted!r}")
                node = node[key]
            if leaf not in node:
                raise KeyError(f"unknown streaming setting {dotted!r}")
            node[leaf] = value
        return StreamingConfig.model_validate(data)


# The profiles differ in five places. Balanced is the documented default above;
# the other two move every knob in the same direction.
_PROFILE_OVERRIDES: dict[Profile, dict[str, Any]] = {
    Profile.FAST: {
        "vad.end_of_speech_ms": 250,
        "vad.pre_roll_ms": 200,
        "asr.min_interval_ms": 300,
        "asr.agreement": 2,
        "asr.max_wait_ms": 1500,
        "mt.min_words": 2,
        "mt.max_wait_ms": 1500,
        "mt.stable_translations": 1,
        "mt.hard_max_wait_ms": 3000,
        "tts.min_words": 2,
        "tts.max_wait_ms": 700,
        "playback.prebuffer_ms": 60,
    },
    Profile.BALANCED: {},
    Profile.QUALITY: {
        "vad.end_of_speech_ms": 550,
        "asr.min_interval_ms": 700,
        "asr.agreement": 3,
        "asr.max_wait_ms": 4000,
        "asr.unstable_tail_ms": 300,
        "mt.min_words": 5,
        "mt.commit_on_comma": False,
        "mt.max_wait_ms": 4500,
        "mt.stable_translations": 2,
        "mt.hard_max_wait_ms": 8000,
        "tts.min_words": 4,
        "tts.max_wait_ms": 2000,
        "playback.prebuffer_ms": 200,
    },
}


def profile_config(
    profile: Profile | str, overrides: dict[str, Any] | None = None
) -> StreamingConfig:
    profile = Profile(profile)
    cfg = StreamingConfig().with_overrides({"profile": profile, **_PROFILE_OVERRIDES[profile]})
    return cfg.with_overrides(overrides or {})


def profile_overrides(profile: Profile | str) -> dict[str, Any]:
    """The knobs a profile changes relative to Balanced (for the docs and the GUI)."""
    return dict(_PROFILE_OVERRIDES[Profile(profile)])
