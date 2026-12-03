"""Messages that travel between the streaming workers.

Every message is a frozen dataclass and every numpy array it carries is made
read-only before it is queued, so a consumer can never mutate what a producer
still holds (types.py explains why this matters once stages run concurrently).

Identity and time on every message:

- ``stream_id``  one per session; a message from an old session is a bug.
- ``seq``        per producer, starts at 0, +1 per message on that queue. The
                 consumer checks it, so a lost or duplicated message fails loudly.
- ``segment_id`` one per VAD speech segment, carried downstream so a
                 translation can be traced back to the speech that caused it.
- ``audio_*_s``  *audio time*: seconds since the session's first input sample.
                 Deterministic, the same in a replay and on a microphone.
- ``created_s``  *wall time*: ``time.monotonic()`` when the message was made.
                 Only ever subtracted from another monotonic reading.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from s2st.types import TimedWord


def frozen_array(samples: np.ndarray) -> np.ndarray:
    """A float32, C-contiguous, read-only view (copied only when needed)."""
    out = np.ascontiguousarray(samples, dtype=np.float32)
    if out is samples and out.flags.writeable:
        out = out.copy()
    out.setflags(write=False)
    return out


class EndpointReason(StrEnum):
    SILENCE = "silence"  # VAD saw end_of_speech_ms of silence: a real pause
    MAX_LENGTH = "max_length"  # forced split of a long segment: NOT a linguistic boundary
    STOP = "stop"  # the session is ending; flush everything


# --- capture -> VAD ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AudioChunk:
    stream_id: str
    seq: int
    samples: np.ndarray  # mono float32 at the capture rate, read-only
    sample_rate: int
    audio_start_s: float
    created_s: float

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate

    @property
    def nbytes(self) -> int:
        return int(self.samples.nbytes)


# --- VAD -> ASR ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpeechStart:
    stream_id: str
    seq: int
    segment_id: int
    audio_start_s: float  # includes the pre-roll
    created_s: float
    continuation: bool = False
    """True when the previous segment was split for length: same sentence, probably."""


@dataclass(frozen=True, slots=True)
class SpeechAudio:
    stream_id: str
    seq: int
    segment_id: int
    samples: np.ndarray  # mono float32 16 kHz, read-only
    sample_rate: int
    audio_start_s: float
    created_s: float

    @property
    def audio_end_s(self) -> float:
        return self.audio_start_s + len(self.samples) / self.sample_rate

    @property
    def nbytes(self) -> int:
        return int(self.samples.nbytes)


@dataclass(frozen=True, slots=True)
class SpeechEnd:
    stream_id: str
    seq: int
    segment_id: int
    audio_end_s: float  # includes the trailing pad
    reason: EndpointReason
    created_s: float
    turn_id: int | None = None
    """The speculative turn this end confirms, if one was open."""
    turn_probability: float | None = None
    """Smart Turn's verdict for that turn (None: no detector was asked)."""


@dataclass(frozen=True, slots=True)
class TurnCandidate:
    """The speaker paused for turn.speculate_after_ms: the segment may be over.

    Downstream stages may compute, ahead of time, what the end of this segment
    would produce, and cache it. Nothing speculative is ever emitted as a commit
    or played: the segment's SpeechEnd (confirmed) or more SpeechAudio (resumed)
    follows in order, and the normal commit path then finds its results cached.
    All the segment's audio, trailing pad included, precedes this message.
    """

    stream_id: str
    seq: int
    segment_id: int
    turn_id: int
    audio_end_s: float
    probability: float | None  # Smart Turn's P(complete); None when no detector was asked
    created_s: float


@dataclass(frozen=True, slots=True)
class TurnResumed:
    """Speech resumed after a TurnCandidate: that turn is lost. Precedes the resumed audio."""

    stream_id: str
    seq: int
    segment_id: int
    turn_id: int
    created_s: float


# --- ASR -> translation -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TranscriptCommit:
    """Newly committed source words. Never repeats, never revises an earlier commit."""

    stream_id: str
    seq: int
    segment_id: int
    words: tuple[TimedWord, ...]  # units: words, or characters for unspaced scripts
    text: str  # the units joined the way the language joins them
    endpoint: EndpointReason | None
    """Set when this commit closes a VAD segment (possibly with no new words)."""
    reason: str  # which rule committed it, for the decision log
    created_s: float

    @property
    def audio_end_s(self) -> float | None:
        return self.words[-1].end_s if self.words else None


@dataclass(frozen=True, slots=True)
class SpeculativeTranscript:
    """What ASR would commit if the candidate turn ends now. Never translated for good."""

    stream_id: str
    seq: int
    segment_id: int
    turn_id: int
    words: tuple[TimedWord, ...]
    text: str
    created_s: float


# --- translation -> TTS -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TranslationCommit:
    """A committed piece of target text, the translation of `source_text`."""

    stream_id: str
    seq: int
    segment_id: int
    source_text: str
    text: str
    source_audio_start_s: float | None  # start of the first source word it covers
    source_audio_end_s: float | None  # end of the last source word it covers
    reason: str
    utterance_end: bool  # the speaker paused: TTS should not hold text back
    created_s: float


@dataclass(frozen=True, slots=True)
class SpeculativeTranslation:
    """The commits translation would emit if the candidate turn ends now (seq -1 inside)."""

    stream_id: str
    seq: int
    turn_id: int
    commits: tuple[TranslationCommit, ...]
    created_s: float


# --- TTS -> playback ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SynthesizedAudio:
    stream_id: str
    seq: int
    segment_id: int
    text: str
    samples: np.ndarray  # mono float32 at the *output device* rate, read-only
    sample_rate: int
    source_audio_start_s: float | None  # first source word this audio translates
    source_audio_end_s: float | None  # last source word this audio translates
    created_s: float
    utterance_end: bool = False  # the last phrase before a pause by the speaker
    speculative_hit: bool = False  # synthesized ahead of time, during a speculative turn

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate

    @property
    def nbytes(self) -> int:
        return int(self.samples.nbytes)


# --- control ------------------------------------------------------------------------------


class EOSReason(StrEnum):
    STOP = "stop"  # user stopped: flush everything that is in flight
    END_OF_INPUT = "end_of_input"  # file source ran out: same as STOP
    CANCEL = "cancel"  # abort: drop in-flight work (and count it)
    ERROR = "error"  # an upstream worker failed


@dataclass(frozen=True, slots=True)
class EndOfStream:
    stream_id: str
    seq: int
    reason: EOSReason
    created_s: float

    @property
    def flush(self) -> bool:
        return self.reason in (EOSReason.STOP, EOSReason.END_OF_INPUT)


# --- observation (workers -> GUI / telemetry, never between workers) ---------------------


class Stage(StrEnum):
    CAPTURE = "capture"
    VAD = "vad"
    ASR = "asr"
    TRANSLATE = "translate"
    TTS = "tts"
    PLAYBACK = "playback"


@dataclass(frozen=True, slots=True)
class Event:
    """Something an observer may want to see. Published synchronously by the worker thread."""

    kind: str
    stream_id: str
    stage: Stage
    at_s: float  # monotonic
    data: dict = field(default_factory=dict)
