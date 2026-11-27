"""ASR backend: Paraformer through FunASR (CUDA / CPU). Default model is Chinese."""

from __future__ import annotations

from funasr import AutoModel

from s2st.backends._common import UNKNOWN_LANGUAGE, checked_samples, pick_device, text_of
from s2st.registry import register
from s2st.types import Audio, Transcript


@register("asr", "paraformer")
class ParaformerASR:
    sample_rate = 16_000

    def __init__(
        self, model: str = "paraformer-zh", device: str = "auto", strip_spaces: bool = True
    ) -> None:
        """strip_spaces: Paraformer separates Chinese characters with spaces; remove them.
        Turn this off for paraformer-en."""
        self._model = AutoModel(
            model=model, device=pick_device(device), disable_update=True, disable_pbar=True
        )
        self._strip_spaces = strip_spaces

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        samples = checked_samples(audio, self.sample_rate)
        if samples is None:
            return Transcript("", language or UNKNOWN_LANGUAGE)
        results = self._model.generate(input=samples)
        text = text_of(results[0]) if results else ""
        if self._strip_spaces:
            text = text.replace(" ", "")
        return Transcript(text, language or UNKNOWN_LANGUAGE)
