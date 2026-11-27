"""ASR backend: any speech-to-text model that mlx-audio can load (Apple Silicon only).

Covers, by changing `model`:

- mlx-community/whisper-large-v3-turbo   (MLX Audio Whisper)
- mlx-community/parakeet-tdt-0.6b-v3     (Parakeet TDT; set pass_language: false)
- atlasia/moulsot.v0.3                   (Qwen3-ASR fine-tune, Darija; set pass_language: false)
- fihriaLab/fihrIA-ASR-0.6B / -1.7B      (Qwen3-ASR fine-tune, Darija; set pass_language: false)

For the Qwen3-ASR family mlx-audio turns ISO codes it knows into language
names ("ar" becomes "Arabic") and sends anything else unchanged, so a code
such as "ary" would be forced on the model as is. Let these models detect.

MLX models share one Metal command queue. Two threads running MLX inference at
the same time abort the process, so from M2 on every MLX call in the server
must go through one lock or one worker thread.
"""

from __future__ import annotations

import re
from typing import Any

import mlx.core as mx
from mlx_audio.stt.utils import load_model

from s2st.backends._common import UNKNOWN_LANGUAGE, checked_samples, text_of
from s2st.registry import register
from s2st.types import Audio, TimedWord, Transcript

_WHISPER_SIZE = re.compile(
    r"whisper-(large-v3-turbo|large-v3|large-v2|large|medium|small|base|tiny)"
)


# Qwen3-ASR models that detect the language start their output with it:
#   "language Darija<asr_text>..."  or  "language Darija ..."
# mlx-audio strips the tagged form only; fine-tunes such as fihrIA emit the
# untagged one, which then leaks into the transcript.
_LANGUAGE_PREFIX = re.compile(r"\s*language\s+([A-Za-z]+)\s*(?:<asr_text>)?\s*(.*)", re.DOTALL)
_LANGUAGE_NAME_TO_CODE = {"darija": "ary", "arabic": "ar", "french": "fr", "english": "en"}


def split_language_prefix(text: str) -> tuple[str | None, str]:
    """Return (language name or None, transcript)."""
    match = _LANGUAGE_PREFIX.match(text)
    if match is None:
        return None, text.strip()
    return match.group(1), match.group(2).strip()


def _original_whisper_repo(model: str) -> str:
    """mlx-community/whisper-large-v3-turbo -> openai/whisper-large-v3-turbo."""
    match = _WHISPER_SIZE.search(model)
    return f"openai/whisper-{match.group(1) if match else 'large-v3'}"


@register("asr", "mlx_stt")
class MLXAudioASR:
    sample_rate = 16_000

    def __init__(
        self,
        model: str = "mlx-community/whisper-large-v3-turbo",
        pass_language: bool = True,
        model_language: str | None = None,
        generate_kwargs: dict[str, Any] | None = None,
        processor_repo: str | None = None,
    ) -> None:
        """
        pass_language: forward the request language to the model. Whisper takes
            ISO codes; Parakeet takes no language at all.
        model_language: if set, always send this instead of the request language
            (for example "Arabic", to force a Qwen3-ASR fine-tune).
        generate_kwargs: extra arguments for model.generate. For Whisper,
            {temperature: 0.0, condition_on_previous_text: false} makes decoding
            deterministic.
        processor_repo: where to get the Whisper tokenizer and feature extractor
            when the MLX repo does not ship them. Defaults to the matching
            openai/whisper-* repo.
        """
        self._model = load_model(model)
        # Several mlx-community Whisper conversions have no preprocessor_config.json.
        # mlx-audio then loads the weights, warns, and fails on the first generate().
        if getattr(self._model, "_processor", "not a whisper model") is None:
            from transformers import WhisperProcessor

            self._model._processor = WhisperProcessor.from_pretrained(
                processor_repo or _original_whisper_repo(model)
            )
        self._pass_language = pass_language
        self._model_language = model_language
        self._generate_kwargs = dict(generate_kwargs or {})
        # Streaming capability (ports.WordTimestampASR), only where the model has word times:
        # Parakeet/NeMo-style aligned tokens, or Whisper's cross-attention word timestamps.
        kind = type(self._model).__module__
        self._word_times = "parakeet" in kind or "nemo" in kind or "whisper" in kind
        if self._word_times:
            self.transcribe_words = self._transcribe_words

    def _generate(self, samples, language: str | None, **extra: Any) -> tuple[Any, str | None]:
        kwargs = {**self._generate_kwargs, **extra}
        hint = self._model_language or (language if self._pass_language else None)
        if hint:
            kwargs["language"] = hint
        return self._model.generate(mx.array(samples), **kwargs), hint

    def _transcribe_words(
        self, audio: Audio, language: str | None = None
    ) -> tuple[list[TimedWord], str]:
        samples = checked_samples(audio, self.sample_rate)
        if samples is None:
            return [], language or UNKNOWN_LANGUAGE
        is_whisper = "whisper" in type(self._model).__module__
        result, _ = self._generate(
            samples, language, **({"word_timestamps": True} if is_whisper else {})
        )
        detected = getattr(result, "language", None)
        detected = detected if isinstance(detected, str) and detected else None
        return words_of(result), language or detected or UNKNOWN_LANGUAGE

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        samples = checked_samples(audio, self.sample_rate)
        if samples is None:
            return Transcript("", language or UNKNOWN_LANGUAGE)
        result, hint = self._generate(samples, language)
        detected = getattr(result, "language", None)
        qwen_family = isinstance(detected, list)  # mlx-audio's Qwen3-ASR: one entry per segment
        if qwen_family:
            detected = next((d for d in detected if d), None)
        detected = detected if isinstance(detected, str) and detected else None
        text = text_of(result)
        if qwen_family and detected is None and not hint:
            # Only for Qwen3-ASR models left to detect that reported nothing. Whisper or
            # Parakeet text that happens to start with "language ..." is left alone.
            name, text = split_language_prefix(text)
            detected = _LANGUAGE_NAME_TO_CODE.get(name.lower(), name) if name else None
        return Transcript(text, language or detected or UNKNOWN_LANGUAGE)


def words_of(result: Any) -> list[TimedWord]:
    """Word times from an mlx-audio result.

    - Parakeet / NeMo (AlignedResult): sentences -> sub-word tokens with start/end;
      a token starting with a space starts a new word.
    - Whisper (word_timestamps=True): segments -> words with start/end.
    """
    words: list[TimedWord] = []
    for sentence in getattr(result, "sentences", None) or []:
        for token in sentence.tokens:
            if token.text.startswith(" ") or not words:
                words.append(TimedWord(token.text.strip(), float(token.start), float(token.end)))
            else:
                last = words[-1]
                words[-1] = TimedWord(last.text + token.text, last.start_s, float(token.end))
    if words or getattr(result, "sentences", None):
        return [w for w in words if w.text]
    for segment in getattr(result, "segments", None) or []:
        for w in segment.get("words", []) if isinstance(segment, dict) else []:
            text = str(w.get("word", "")).strip()
            if text:
                words.append(TimedWord(text, float(w["start"]), float(w["end"])))
    return words
