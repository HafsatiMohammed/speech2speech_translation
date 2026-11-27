"""TTS backend: Meta MMS-TTS (facebook/mms-tts-<iso639-3>) or any VITS checkpoint, via Transformers.

One checkpoint speaks one language, so the language is a constructor
parameter and `synthesize` accepts only that language (as its ISO 639-1 or
639-3 code). `language: fr` loads facebook/mms-tts-fra; a three-letter code
not in ISO1_TO_ISO3 is used as is (`language: tgl`). `model` overrides the
repo, for VITS checkpoints outside MMS.

VITS samples noise in the flow and the duration predictor, so torch is
seeded with `seed` before every call.

Quirks absorbed here:
- Checkpoints for non-Latin scripts expect romanized input (tokenizer
  `is_uroman`). Without the `uroman` package Transformers only logs a warning
  and the model reads garbage, so the constructor fails instead.
- Text made only of characters outside the vocabulary tokenizes to nothing;
  that is answered with empty audio, not a model call on zero tokens.
- No truncation: the tokenizer would otherwise cut long text silently.
- facebook/mms-tts-* are CC-BY-NC-4.0 (non-commercial).
"""

from __future__ import annotations

import torch
from transformers import AutoTokenizer, VitsModel

from s2st.backends._common import pick_device
from s2st.backends._tts import (
    empty_audio,
    is_blank,
    map_language,
    normalize_code,
    seed_everything,
    to_audio,
)
from s2st.registry import register
from s2st.types import Audio

NAME = "mms_tts"

ISO1_TO_ISO3 = {
    "en": "eng", "fr": "fra", "es": "spa", "de": "deu", "ar": "ara", "ko": "kor", "hi": "hin",
    "bg": "bul", "ca": "cat", "nl": "nld", "fi": "fin", "el": "ell", "he": "heb", "hu": "hun",
    "is": "isl", "id": "ind", "kn": "kan", "kk": "kaz", "lv": "lav", "mr": "mar", "fa": "fas",
    "pl": "pol", "pt": "por", "ro": "ron", "ru": "rus", "sw": "swh", "sv": "swe", "tl": "tgl",
    "ta": "tam", "th": "tha", "tr": "tur", "uk": "ukr", "ur": "urd", "vi": "vie", "cy": "cym",
}  # fmt: skip


def iso3(language: str) -> str:
    code = normalize_code(language)
    if len(code) == 3:
        return code
    return map_language(NAME, code, ISO1_TO_ISO3)


@register("tts", NAME)
class MMSTTS:
    def __init__(
        self,
        language: str = "en",
        model: str | None = None,
        revision: str | None = None,
        speaking_rate: float | None = None,
        noise_scale: float | None = None,
        noise_scale_duration: float | None = None,
        speaker_id: int | None = None,
        seed: int | None = 0,
        device: str = "auto",
    ) -> None:
        """
        language: the ISO 639-1 or 639-3 code this instance speaks.
        model: a VITS repo; default facebook/mms-tts-<iso639-3 of language>.
        speaking_rate, noise_scale, noise_scale_duration: None keeps the
            checkpoint's config (1.0, 0.667, 0.8).
        speaker_id: for multi-speaker VITS checkpoints; MMS has one speaker.
        """
        code3 = iso3(language)
        repo = model or f"facebook/mms-tts-{code3}"
        self._device = pick_device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        self._model = VitsModel.from_pretrained(repo, revision=revision).to(self._device).eval()
        for key, value in (
            ("speaking_rate", speaking_rate),
            ("noise_scale", noise_scale),
            ("noise_scale_duration", noise_scale_duration),
        ):
            if value is not None:
                setattr(self._model, key, value)  # VitsModel reads these off itself
        if getattr(self._tokenizer, "is_uroman", False):
            import uroman  # noqa: F401  (raises ImportError if missing: see module docstring)
        self.sample_rate = int(self._model.config.sampling_rate)
        self._languages = {normalize_code(language): code3, code3: code3}
        self._speaker_id = speaker_id
        self._seed = seed

    def synthesize(self, text: str, language: str) -> Audio:
        map_language(NAME, language, self._languages)
        if is_blank(text):
            return empty_audio(self.sample_rate)
        inputs = self._tokenizer(text, return_tensors="pt")
        if inputs.input_ids.numel() == 0:
            return empty_audio(self.sample_rate)
        seed_everything(self._seed)
        with torch.inference_mode():
            output = self._model(
                input_ids=inputs.input_ids.to(self._device),
                attention_mask=inputs.attention_mask.to(self._device),
                speaker_id=self._speaker_id,
            )
        return to_audio(NAME, output.waveform[0], self.sample_rate)
