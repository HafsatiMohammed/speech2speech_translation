"""ASR backend: Parakeet TDT through nano-parakeet (CUDA / CPU, no NeMo install).

Default model: nvidia/parakeet-tdt-0.6b-v3 (25 European languages).
"""

from __future__ import annotations

from nano_parakeet import from_pretrained

from s2st.backends._common import UNKNOWN_LANGUAGE, checked_samples, pick_device, text_of
from s2st.registry import register
from s2st.types import Audio, Transcript


@register("asr", "nano_parakeet")
class NanoParakeetASR:
    sample_rate = 16_000

    def __init__(self, model: str = "nvidia/parakeet-tdt-0.6b-v3", device: str = "auto") -> None:
        self._model = from_pretrained(model_name=model, device=pick_device(device))

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        # Parakeet cannot be told the language: it transcribes whatever it hears.
        # The language in the result is the caller's claim, not a detection.
        samples = checked_samples(audio, self.sample_rate)
        if samples is None:
            return Transcript("", language or UNKNOWN_LANGUAGE)
        return Transcript(text_of(self._model.transcribe(samples)), language or UNKNOWN_LANGUAGE)
