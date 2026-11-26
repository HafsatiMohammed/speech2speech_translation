"""Offline cascade: Audio -> ASR -> translation -> TTS -> Audio.

Depends on ports only. It does not know which models it is running.
"""

from __future__ import annotations

from dataclasses import dataclass

from s2st import registry
from s2st.audio import resample
from s2st.config import PipelineConfig
from s2st.ports import ASR, TTS, Translator
from s2st.timing import Trace
from s2st.types import Audio, Transcript, Translation


@dataclass(frozen=True, slots=True)
class PipelineResult:
    transcript: Transcript
    translation: Translation
    audio: Audio
    trace: Trace
    input_duration_s: float

    @property
    def rtf(self) -> float:
        """Real-time factor: processing time / input duration. Below 1 keeps up with speech."""
        if self.input_duration_s == 0:
            return float("inf")
        return self.trace.total_s / self.input_duration_s


class CascadePipeline:
    def __init__(
        self,
        asr: ASR,
        translator: Translator,
        tts: TTS,
        source_language: str,
        target_language: str,
    ) -> None:
        self.asr = asr
        self.translator = translator
        self.tts = tts
        self.source_language = source_language
        self.target_language = target_language

    @classmethod
    def from_config(cls, cfg: PipelineConfig) -> CascadePipeline:
        return cls(
            asr=registry.build("asr", cfg.asr.name, **cfg.asr.params),
            translator=registry.build("translator", cfg.translator.name, **cfg.translator.params),
            tts=registry.build("tts", cfg.tts.name, **cfg.tts.params),
            source_language=cfg.source_language,
            target_language=cfg.target_language,
        )

    def run(self, audio: Audio) -> PipelineResult:
        trace = Trace()
        with trace.span("resample"):
            asr_input = resample(audio, self.asr.sample_rate)
        with trace.span("asr"):
            transcript = self.asr.transcribe(asr_input, language=self.source_language)
        with trace.span("translate"):
            translation = self.translator.translate(
                transcript.text, transcript.language, self.target_language
            )
        with trace.span("tts"):
            speech = self.tts.synthesize(translation.text, self.target_language)
        return PipelineResult(transcript, translation, speech, trace, audio.duration_s)
