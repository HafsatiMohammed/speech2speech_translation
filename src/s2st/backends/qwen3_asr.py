"""ASR backend: Qwen3-ASR through native Transformers (the "-hf" checkpoints).

Needs transformers >= 5.13. For checkpoints in the original Qwen format
(atlasia/moulsot.v0.3, fihriaLab/fihrIA-ASR-*) use qwen_asr.py instead; the two
cannot share an environment because the qwen-asr package pins transformers 4.57.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor
from transformers.models.qwen3_asr.processing_qwen3_asr import LANGUAGE_CODE_TO_NAME

from s2st.backends._common import UNKNOWN_LANGUAGE, checked_samples, pick_device
from s2st.registry import register
from s2st.types import Audio, Transcript

_NAME_TO_CODE = {name.lower(): code for code, name in LANGUAGE_CODE_TO_NAME.items()}


def _pick_dtype(dtype: str, device: str) -> torch.dtype:
    if dtype != "auto":
        return getattr(torch, dtype)
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float16 if device.startswith("mps") else torch.float32


@register("asr", "qwen3_asr")
class Qwen3ASR:
    sample_rate = 16_000

    def __init__(
        self,
        model: str = "Qwen/Qwen3-ASR-0.6B-hf",
        revision: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 256,
        model_language: str = "request",
    ) -> None:
        """
        model_language: what to tell the model about the language.
            "request": forward the pipeline's language if the checkpoint knows it,
                       otherwise let the model detect.
            "auto":    never force; always let the model detect.
            anything else is sent as is (a code such as "zh" or a name such as "Chinese").
        """
        self._device = pick_device(device)
        self._dtype = _pick_dtype(dtype, self._device)
        self._processor = AutoProcessor.from_pretrained(model, revision=revision)
        loaded = AutoModelForMultimodalLM.from_pretrained(
            model, revision=revision, dtype=self._dtype
        )
        self._model = loaded.to(self._device).eval()
        self._max_new_tokens = max_new_tokens
        self._model_language = model_language

    def _hint(self, language: str | None) -> str | None:
        if self._model_language == "auto":
            return None
        if self._model_language != "request":
            return self._model_language
        if language and language.lower() in LANGUAGE_CODE_TO_NAME:
            return language.lower()
        return None

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        samples = checked_samples(audio, self.sample_rate)
        if samples is None:
            return Transcript("", language or UNKNOWN_LANGUAGE)

        request: dict[str, object] = {"audio": samples}
        hint = self._hint(language)
        if hint:
            request["language"] = hint
        inputs = self._processor.apply_transcription_request(**request)
        inputs = inputs.to(self._device, self._dtype)
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens, do_sample=False
            )
        generated = output_ids[:, inputs["input_ids"].shape[1] :]

        text = self._processor.decode(generated, return_format="transcription_only")[0].strip()
        detected = None
        if not hint:
            parsed = self._processor.decode(generated, return_format="parsed")[0]
            name = parsed.get("language") if isinstance(parsed, dict) else None
            detected = _NAME_TO_CODE.get(name.lower()) if name else None
        return Transcript(text, language or detected or UNKNOWN_LANGUAGE)
