"""ASR backend: Lightning Whisper MLX (Apple Silicon only).

`model` is one of the library's short names: tiny, small, base, medium, large,
large-v2, large-v3, distil-small.en, distil-medium.en, distil-large-v2,
distil-large-v3. Weights are downloaded to ./mlx_models/ in the working directory.
"""

from __future__ import annotations

from lightning_whisper_mlx import LightningWhisperMLX

from s2st.backends._common import UNKNOWN_LANGUAGE, checked_samples, text_of
from s2st.registry import register
from s2st.types import Audio, Transcript


@register("asr", "lightning_whisper_mlx")
class LightningWhisperMLXASR:
    sample_rate = 16_000

    def __init__(
        self, model: str = "distil-large-v3", batch_size: int = 6, quant: str | None = None
    ) -> None:
        self._model = LightningWhisperMLX(model=model, batch_size=batch_size, quant=quant)

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        samples = checked_samples(audio, self.sample_rate)
        if samples is None:
            return Transcript("", language or UNKNOWN_LANGUAGE)
        result = self._model.transcribe(samples, language=language)
        return Transcript(text_of(result), language or result.get("language") or UNKNOWN_LANGUAGE)
