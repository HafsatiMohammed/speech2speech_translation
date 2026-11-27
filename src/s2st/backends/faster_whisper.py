"""ASR backend: faster-whisper (CTranslate2 Whisper)."""

from __future__ import annotations

from faster_whisper import WhisperModel

from s2st.registry import register
from s2st.types import Audio, Transcript


@register("asr", "faster_whisper")
class FasterWhisperASR:
    sample_rate = 16_000

    def __init__(
        self,
        model: str = "small",
        device: str = "auto",
        compute_type: str = "default",
        beam_size: int = 5,
    ) -> None:
        self._model = WhisperModel(model, device=device, compute_type=compute_type)
        self._beam_size = beam_size

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        if audio.sample_rate != self.sample_rate:
            raise ValueError(f"expected {self.sample_rate} Hz, got {audio.sample_rate} Hz")
        if len(audio.samples) == 0:
            return Transcript("", language or "und")
        segments, info = self._model.transcribe(
            audio.samples,
            language=language,
            beam_size=self._beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments)  # segments is lazy: decoding runs here
        return Transcript(text, language or info.language)
