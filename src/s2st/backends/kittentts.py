"""TTS backend: KittenTTS small ONNX models through the `kittenml` package.

Covers, by changing `model` (the repo's config.json decides the family):

- KittenML/kitten-tts-mini-0.8, kitten-tts-nano-0.8   (0.8 ONNX, English only)
- KittenML/kitten-tts-2-nano, kitten-tts-2-mini        (KittenTTS 2 tiny, multilingual)

The large KittenTTS 2 language model (KittenML/kitten-tts-2: voice cloning,
sampling presets, vLLM/MLX runtimes) is a different model behind the same
entry point and is rejected here; it would need its own adapter.

Quirks absorbed here:
- The 0.8 `KittenTTS.generate` prints every input to stdout, so the adapter
  calls the inner ONNX model's chunk API instead.
- The 0.8 checkpoints have 512 positions. The library cuts text at 400
  characters, which does not bound phonemes (acronyms, numbers expand), so a
  chunk over the limit is split again at a space before it reaches ONNX.
- Neither family samples: no seed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from kittenml import KittenTTS as _load
from kittenml.preprocess import chunk_text

from s2st.backends._tts import concat_audio, empty_audio, is_blank, map_language, to_audio
from s2st.registry import register
from s2st.types import Audio

NAME = "kittentts"
MAX_TOKENS = 512  # positions of the 0.8 ONNX checkpoints, boundary tokens included


@register("tts", NAME)
class KittenTTS:
    def __init__(
        self,
        model: str = "KittenML/kitten-tts-mini-0.8",
        voice: str | None = None,
        speed: float = 1.0,
        device: str = "cpu",
    ) -> None:
        """
        voice: 0.8 models: "Bella", "Jasper", "Luna", "Bruno", "Rosie", "Hugo",
            "Kiki", "Leo" (or the expr-voice-* ids); default "Bruno".
            KittenTTS 2 tiny: a voice name of the requested language; default:
            that language's first voice. A voice from another language is an error.
        device: ONNX execution provider: "cpu", "cuda" or "amd_gpu".
        """
        loaded: Any = _load(model, backend=device)
        if type(loaded).__name__ == "KittenTTS2":
            raise ValueError(
                f"kittentts: {model} is a KittenTTS 2 language model; this adapter covers "
                "the 0.8 ONNX and the KittenTTS 2 nano/pico/mini models only"
            )
        self._tiny = hasattr(loaded, "languages")
        self._model = loaded if self._tiny else loaded.model  # 0.8: the inner ONNX model
        self.sample_rate = int(getattr(self._model, "sample_rate", 24_000))
        self._languages = {code: code for code in loaded.languages} if self._tiny else {"en": "en"}
        self._voice = voice if voice or self._tiny else "Bruno"
        self._speed = speed
        if not self._tiny and not self._known_legacy_voice(self._voice):
            raise ValueError(f"kittentts: unknown voice {self._voice!r}")

    def _known_legacy_voice(self, voice: str) -> bool:
        return self._model.voice_aliases.get(voice, voice) in self._model.available_voices

    def synthesize(self, text: str, language: str) -> Audio:
        lang = map_language(NAME, language, self._languages)
        if is_blank(text):
            return empty_audio(self.sample_rate)
        if self._tiny:
            samples = self._model.generate(
                text, voice=self._voice, language=lang, speed=self._speed
            )
            return to_audio(NAME, samples, self.sample_rate)
        return concat_audio(NAME, self._legacy_chunks(text), self.sample_rate)

    def _legacy_chunks(self, text: str) -> list[np.ndarray]:
        pending = list(reversed(chunk_text(self._model.preprocessor(text))))
        out = []
        while pending:
            chunk = pending.pop()
            ids = self._model._prepare_inputs(chunk, self._voice, self._speed)["input_ids"]
            if ids.shape[-1] > MAX_TOKENS:
                parts = _split_in_two(chunk)
                if parts is None:
                    raise ValueError(f"kittentts: cannot fit {chunk!r} in {MAX_TOKENS} tokens")
                pending.extend(reversed(parts))
                continue
            out.append(self._model.generate_single_chunk(chunk, self._voice, self._speed))
        return out


def _split_in_two(chunk: str) -> list[str] | None:
    middle = len(chunk) // 2
    cut = chunk.rfind(" ", 0, middle + 1)
    cut = cut if cut > 0 else middle
    parts = [p for p in (chunk[:cut].strip(), chunk[cut:].strip()) if p]
    return parts if len(parts) == 2 else None
