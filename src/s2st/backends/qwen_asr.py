"""ASR backend: Qwen3-ASR checkpoints in the original format, via the qwen-asr package.

This is the adapter for the two Moroccan Darija models, both fine-tunes of Qwen3-ASR:

- atlasia/moulsot.v0.3        (model card calls it with language "Arabic")
- fihriaLab/fihrIA-ASR-1.7B   (model card: do not force a language; set model_language: auto)
- fihriaLab/fihrIA-ASR-0.6B

qwen-asr 0.0.6 pins transformers 4.57.6, so this backend needs its own
environment, separate from qwen3_asr.py (transformers >= 5.13).
"""

from __future__ import annotations

import re

import torch
from qwen_asr import Qwen3ASRModel

from s2st.backends._common import UNKNOWN_LANGUAGE, checked_samples, pick_device
from s2st.registry import register
from s2st.types import Audio, Transcript

# The language names qwen-asr 0.0.6 accepts, keyed by the codes the pipeline uses.
ISO_TO_NAME = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic", "de": "German",
    "fr": "French", "es": "Spanish", "pt": "Portuguese", "id": "Indonesian", "it": "Italian",
    "ko": "Korean", "ru": "Russian", "th": "Thai", "vi": "Vietnamese", "ja": "Japanese",
    "tr": "Turkish", "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech", "fil": "Filipino",
    "fa": "Persian", "el": "Greek", "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}  # fmt: skip
_NAME_TO_ISO = {name.lower(): code for code, name in ISO_TO_NAME.items()} | {"darija": "ary"}

# With auto-detection the raw output starts with the language, with or without the tag:
#   "language Darija<asr_text>..."   or   "language Darija ..."
_LANGUAGE_PREFIX = re.compile(r"\s*language\s+([A-Za-z]+)\s*(?:<asr_text>)?\s*(.*)", re.DOTALL)


def split_language_prefix(raw: str) -> tuple[str | None, str]:
    """Return (language name or None, transcript) from a raw auto-detect output."""
    match = _LANGUAGE_PREFIX.match(raw)
    if match is None:
        return None, raw.strip()
    return match.group(1), match.group(2).strip()


@register("asr", "qwen_asr")
class QwenASR:
    sample_rate = 16_000

    def __init__(
        self,
        model: str = "atlasia/moulsot.v0.3",
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 256,
        model_language: str = "request",
    ) -> None:
        """
        model_language: what to tell the model about the language.
            "request": forward the pipeline's language if qwen-asr knows it
                       ("ar" becomes "Arabic"), otherwise let the model detect.
            "auto":    never force; always let the model detect.
            anything else is sent as is and must be a qwen-asr language name.
        """
        resolved = pick_device(device)
        if dtype == "auto":
            dtype = "bfloat16" if resolved.startswith("cuda") else "float32"
        self._model = Qwen3ASRModel.from_pretrained(
            model,
            dtype=getattr(torch, dtype),
            device_map=resolved,
            max_new_tokens=max_new_tokens,
        )
        self._model_language = model_language

    def _hint(self, language: str | None) -> str | None:
        if self._model_language == "auto":
            return None
        if self._model_language != "request":
            return self._model_language
        return ISO_TO_NAME.get(language.lower()) if language else None

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        samples = checked_samples(audio, self.sample_rate)
        if samples is None:
            return Transcript("", language or UNKNOWN_LANGUAGE)

        hint = self._hint(language)
        result = self._model.transcribe(audio=(samples, self.sample_rate), language=hint)[0]
        text, detected = result.text.strip(), result.language or None
        if hint is None and detected is None:
            # A fine-tune can emit a language name the package does not know
            # ("Darija"); then the name is left inside the text.
            detected, text = split_language_prefix(result.text)
        code = _NAME_TO_ISO.get(detected.split(",")[0].lower()) if detected else None
        return Transcript(text, language or code or UNKNOWN_LANGUAGE)
