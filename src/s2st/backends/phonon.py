"""TTS backend: Gradium Phonon through `ptts` (Rust runtime, no PyTorch).

Covers, by changing `model`:

- gradium/phonon-31m-en              (default, Apache-2.0)
- gradium/phonon-40m-{en,fr,de,es,pt}, phonon-40m-multilingual   (CC-BY-NC-4.0,
  gated on Hugging Face: request access, then set HF_TOKEN)

`ptts.TTS` normalizes text (numbers, symbols) for one language chosen at
load time, so that language is a constructor parameter and `synthesize`
accepts only it. It must also be one the checkpoint was trained on.

`TTS.synth` is the library's non-streaming call; it samples with an explicit
seed, which the adapter passes on every call.

Quirks absorbed here:
- `model` wants "hf://owner/name[@revision]"; a bare "owner/name" (the
  deprecated spelling) is converted, and `revision` is appended.
- A voice the checkpoint lacks is looked up in the voice catalog
  (gradium/phonon-voices) by name and downloaded on first use.
"""

from __future__ import annotations

import ptts

from s2st.backends._tts import empty_audio, is_blank, map_language, normalize_code, to_audio
from s2st.registry import register
from s2st.types import Audio

NAME = "phonon"
NORMALIZATION_LANGUAGES = (
    "en", "fr", "de", "es", "pt", "ar", "hi", "ko", "pl", "sv", "fi", "no", "it", "nl", "ja",
    "zh", "da", "tr",
)  # fmt: skip


def hub_path(model: str, revision: str | None) -> str:
    path = model if model.startswith(("hf://", ".", "/")) else f"hf://{model}"
    if revision and path.startswith("hf://") and "@" not in path:
        path = f"{path}@{revision}"
    return path


@register("tts", NAME)
class PhononTTS:
    def __init__(
        self,
        model: str = "gradium/phonon-31m-en",
        revision: str | None = None,
        language: str = "en",
        voice: str | None = None,
        temperature: float = 0.3,
        seed: int = 0,
        quant: str = "q8_0",
        device: str = "cpu",
        num_threads: int | None = None,
    ) -> None:
        """
        language: the ISO code this instance speaks; also selects ptts' text normalizer.
        voice: a checkpoint or catalog voice name ("Zoey", ...); None: the checkpoint's own.
        device: "cpu" or "metal" (ptts.available_devices()).
        quant: weight format (ptts.available_quants()), e.g. "f32", "q8_0", "q4k".
        """
        code = map_language(NAME, language, {c: c for c in NORMALIZATION_LANGUAGES})
        if num_threads is not None:
            ptts.set_num_threads(num_threads)  # before loading: sizes a global pool once
        self._model = ptts.TTS(
            model=hub_path(model, revision),
            device=device,
            quant=quant,
            voice=voice,
            temperature=temperature,
            seed=seed,
            lang=code,
        )
        trained = [normalize_code(lang) for lang in self._model.languages or []]
        if trained and code not in trained:
            raise ValueError(
                f"phonon: {model} was trained on {', '.join(trained)}, not {language!r}"
            )
        self.sample_rate = int(self._model.sample_rate)
        self._language = {code: code}
        self._voice, self._temperature, self._seed = voice, temperature, seed

    def synthesize(self, text: str, language: str) -> Audio:
        map_language(NAME, language, self._language)
        if is_blank(text):
            return empty_audio(self.sample_rate)
        samples = self._model.synth(
            text, voice=self._voice, temperature=self._temperature, seed=self._seed
        )
        return to_audio(NAME, samples, self.sample_rate)
