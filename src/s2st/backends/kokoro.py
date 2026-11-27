"""TTS backend: Kokoro-82M (hexgrad/Kokoro-82M) through the `kokoro` package.

One KModel is loaded in the constructor and shared by one KPipeline per
language. A KPipeline is only the grapheme-to-phoneme front end, so it is
created the first time a language is asked for. English needs nothing more;
Japanese and Chinese need `misaki[ja]` / `misaki[zh]`, which the install extra
does not pull in (they are large).

The model is deterministic: no sampling, so no seed.

Quirks absorbed here:
- KPipeline yields one Result per chunk; the chunks are concatenated.
- Phoneme strings longer than 510 are truncated by the library with only a log
  warning. English is split by the library before that limit; other languages
  are split at 400 characters, which can still exceed it. Not detectable here.
- Voices are lazily downloaded from the model repo (voices/<name>.pt).
"""

from __future__ import annotations

import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel, KPipeline

from s2st.backends._common import pick_device
from s2st.backends._tts import concat_audio, empty_audio, is_blank, map_language
from s2st.registry import register
from s2st.types import Audio

NAME = "kokoro"

# ISO code -> Kokoro lang_code. English is resolved by `english_variant`.
ISO_TO_LANG = {
    "en": None, "es": "e", "fr": "f", "hi": "h", "it": "i", "pt": "p", "ja": "j", "zh": "z",
}  # fmt: skip

# One native voice per Kokoro language (first letter = language, second = gender).
DEFAULT_VOICES = {
    "a": "af_heart", "b": "bf_emma", "e": "ef_dora", "f": "ff_siwis", "h": "hf_alpha",
    "i": "if_sara", "j": "jf_alpha", "p": "pf_dora", "z": "zf_xiaobei",
}  # fmt: skip

_WEIGHTS = {
    "hexgrad/Kokoro-82M": "kokoro-v1_0.pth",
    "hexgrad/Kokoro-82M-v1.1-zh": "kokoro-v1_1-zh.pth",
}


@register("tts", NAME)
class KokoroTTS:
    sample_rate = 24_000

    def __init__(
        self,
        model: str = "hexgrad/Kokoro-82M",
        revision: str | None = None,
        voice: str | None = None,
        english_variant: str = "a",
        speed: float = 1.0,
        device: str = "auto",
    ) -> None:
        """
        voice: one Kokoro voice for every language (e.g. "af_heart"), a comma
            separated blend ("af_bella,af_sky"), or a path to a .pt file. None
            picks a native voice per language (DEFAULT_VOICES).
        english_variant: "a" (American) or "b" (British) for "en".
        """
        if english_variant not in ("a", "b"):
            raise ValueError(f"english_variant must be 'a' or 'b', got {english_variant!r}")
        if model not in _WEIGHTS:
            raise ValueError(f"kokoro: unknown model {model!r}; known: {', '.join(_WEIGHTS)}")
        self._repo, self._revision = model, revision
        config = hf_hub_download(model, "config.json", revision=revision)
        weights = hf_hub_download(model, _WEIGHTS[model], revision=revision)
        self._model = KModel(repo_id=model, config=config, model=weights)
        self._model = self._model.to(pick_device(device)).eval()
        self._voice = voice
        self._english = english_variant
        self._speed = speed
        self._pipelines: dict[str, KPipeline] = {}

    def _lang_code(self, language: str) -> str:
        code = map_language(NAME, language, ISO_TO_LANG)
        return code or self._english

    def _pipeline(self, lang_code: str) -> KPipeline:
        if lang_code not in self._pipelines:
            self._pipelines[lang_code] = KPipeline(
                lang_code=lang_code, repo_id=self._repo, model=self._model
            )
        return self._pipelines[lang_code]

    def _voice_path(self, voice: str) -> str:
        """Download a named voice at the pinned revision; the library would ignore it."""
        if voice.endswith(".pt") or self._revision is None:
            return voice
        return hf_hub_download(self._repo, f"voices/{voice}.pt", revision=self._revision)

    def synthesize(self, text: str, language: str) -> Audio:
        lang_code = self._lang_code(language)  # an unsupported language fails even for ""
        if is_blank(text):
            return empty_audio(self.sample_rate)
        voice = self._voice or DEFAULT_VOICES[lang_code]
        voice = ",".join(self._voice_path(v) for v in voice.split(","))
        with torch.inference_mode():
            pieces = [
                r.audio for r in self._pipeline(lang_code)(text, voice=voice, speed=self._speed)
            ]
        return concat_audio(NAME, pieces, self.sample_rate)
