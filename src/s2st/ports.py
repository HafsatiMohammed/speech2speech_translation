"""The three seams of the cascade.

A backend is anything that satisfies one of these Protocols; no base class to
inherit from. The pipeline depends only on this file, never on a model library.

READ THIS BEFORE M2
-------------------
These signatures are deliberately offline-shaped: one complete input in, one
complete output out, synchronous, no way to cancel. They are correct for M1
and wrong for everything after it. Redesigning them is the first real design
exercise of the project (see docs/ROADMAP.md, M2). Before you read that
section, write down what breaks here when audio arrives 20 ms at a time.

What M2 did with them (docs/streaming_design.md): the three ports stay as
they are, and the streaming pipeline (s2st.streaming) builds incremental
behaviour on top of them: a rolling ASR window with a commitment policy,
retranslation of pending text, phrase-level synthesis. Two *optional*
capabilities below let a backend do better when it can; a backend that lacks
them still works, through the batch method.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from s2st.types import Audio, TimedWord, Transcript, Translation


@runtime_checkable
class ASR(Protocol):
    sample_rate: int
    """The rate this model expects. The pipeline resamples; the backend does not."""

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        """Transcribe a complete utterance.

        Must raise ValueError if audio.sample_rate != self.sample_rate.
        Must not raise on silence (an empty transcript is a valid answer).
        """
        ...


@runtime_checkable
class Translator(Protocol):
    def translate(self, text: str, source_language: str, target_language: str) -> Translation:
        """Translate a complete piece of text. Empty in, empty out."""
        ...


@runtime_checkable
class TTS(Protocol):
    sample_rate: int
    """The rate this model produces."""

    def synthesize(self, text: str, language: str) -> Audio:
        """Synthesize a complete piece of text. Empty text gives zero-length audio."""
        ...


# --- Optional capabilities (checked with isinstance; never required) ------------------------


@runtime_checkable
class WordTimestampASR(Protocol):
    """An ASR that can also say *when* each word was spoken.

    Streaming uses the times to align successive hypotheses of a rolling
    window and to trim audio that is already committed. Without them it falls
    back to counting words (see s2st.streaming.recognizer).
    """

    sample_rate: int

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript: ...

    def transcribe_words(
        self, audio: Audio, language: str | None = None
    ) -> tuple[list[TimedWord], str]:
        """Words with start/end seconds relative to the start of `audio`, and the language.

        Same input rules as `transcribe`. The joined words must equal what
        `transcribe` would return, up to whitespace.
        """
        ...


@runtime_checkable
class ContextualTranslator(Protocol):
    """A translator that can take the preceding (source, target) pairs as context.

    Streaming translates short segments; context keeps pronouns, gender and
    terminology consistent across them. The context must not be translated again.
    """

    def translate(self, text: str, source_language: str, target_language: str) -> Translation: ...

    def translate_in_context(
        self,
        text: str,
        source_language: str,
        target_language: str,
        context: Sequence[tuple[str, str]],
    ) -> Translation: ...
