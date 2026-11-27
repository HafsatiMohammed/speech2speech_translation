"""TTS backend: any text-to-speech model that mlx-audio can load (Apple Silicon only).

Verified with Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice, which mlx-audio loads
straight from the Qwen repo (no mlx-community conversion needed). Other
mlx-audio TTS models go through the same `model.generate(...)` call; they
differ in what `voice` and `lang_code` mean, so:

- for models that report their languages (`get_supported_languages`, as
  Qwen3-TTS does: "english", "french", ...) the ISO code is mapped to that
  name automatically;
- for the others, pass `languages: {iso code: lang_code}` (for example
  {en: a, fr: f} for Kokoro on MLX). `languages` always wins when given.

Qwen3-TTS samples (temperature 0.9 by default), so mx.random is seeded with
`seed` before every call.

Quirks absorbed here:
- `generate` is a generator of per-segment results even with stream=False;
  every segment is collected and joined.
- Qwen3-TTS CustomVoice refuses to run without a speaker, and the speakers
  are lower-case ids ("aiden"), so the default is "aiden".
- MLX models share one Metal command queue: two threads running MLX
  inference at once abort the process (see mlx_stt.py). Fine offline; from M2
  every MLX call must go through one lock or one worker.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
from mlx_audio.tts.utils import load_model

from s2st.backends._tts import concat_audio, empty_audio, is_blank, map_language, seed_everything
from s2st.registry import register
from s2st.types import Audio

NAME = "mlx_tts"

# ISO code -> the language names Qwen3-TTS (and other mlx-audio models) report.
ISO_TO_NAME = {
    "zh": "chinese", "en": "english", "de": "german", "it": "italian", "pt": "portuguese",
    "es": "spanish", "ja": "japanese", "ko": "korean", "fr": "french", "ru": "russian",
    "ar": "arabic", "nl": "dutch", "pl": "polish", "tr": "turkish", "hi": "hindi",
}  # fmt: skip


@register("tts", NAME)
class MLXAudioTTS:
    def __init__(
        self,
        model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        voice: str | None = "aiden",
        instruct: str | None = None,
        reference_audio: str | None = None,
        reference_text: str | None = None,
        languages: dict[str, str] | None = None,
        speed: float = 1.0,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = 0,
        generate_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        voice: the speaker (Qwen3-TTS CustomVoice: serena, vivian, uncle_fu,
            ryan, aiden, ono_anna, sohee, eric, dylan). None for models without
            presets.
        instruct: style instruction (CustomVoice) or voice description (VoiceDesign).
        reference_audio, reference_text: for Base / voice-cloning models.
        languages: {iso code: model lang_code}; see the module docstring.
        temperature, max_tokens: None keeps the model's generation_config.
        generate_kwargs: anything else model.generate accepts (top_k, top_p, ...).
        """
        self._model = load_model(model)
        self.sample_rate = int(self._model.sample_rate)
        self._languages = languages or self._reported_languages()
        if not self._languages:
            raise ValueError(
                f"mlx_tts: {model} does not report its languages;"
                " pass languages: {iso: lang_code}"
            )
        speakers = [s.lower() for s in getattr(self._model, "supported_speakers", None) or []]
        if voice and speakers and voice.lower() not in speakers:
            raise ValueError(f"mlx_tts: unknown voice {voice!r}; speakers: {', '.join(speakers)}")
        self._kwargs: dict[str, Any] = {
            "voice": voice,
            "instruct": instruct,
            "ref_audio": reference_audio,
            "ref_text": reference_text,
            "speed": speed,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **(generate_kwargs or {}),
        }
        self._kwargs = {k: v for k, v in self._kwargs.items() if v is not None}
        self._seed = seed

    def _reported_languages(self) -> dict[str, str]:
        reported = getattr(self._model, "get_supported_languages", lambda: None)() or []
        names = {str(n).lower() for n in reported}
        return {iso: name for iso, name in ISO_TO_NAME.items() if name in names}

    def synthesize(self, text: str, language: str) -> Audio:
        lang_code = map_language(NAME, language, self._languages)
        if is_blank(text):
            return empty_audio(self.sample_rate)
        seed_everything(self._seed)
        results = self._model.generate(text=text, lang_code=lang_code, **self._kwargs)
        pieces = [r.audio for r in results]
        mx.clear_cache()
        return concat_audio(NAME, pieces, self.sample_rate)
