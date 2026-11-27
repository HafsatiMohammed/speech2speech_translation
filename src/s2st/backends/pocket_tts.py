"""TTS backend: Kyutai Pocket TTS through the `pocket-tts` package (CPU-first).

One checkpoint speaks one language, so the language is a constructor
parameter and `synthesize` accepts only that language. Supported: en, fr, de,
es, it, pt, nl (the package's `config/<language>.yaml`); `config` selects a
variant such as "french_24l" or a custom YAML (local path or hf://repo/file@rev).

The model samples (temperature 0.3 by default), so the global torch RNG is
seeded with `seed` before every call: the same text gives the same audio.

Quirks absorbed here:
- `generate_audio` concatenates its own stream and returns [channels, samples].
- If the voice-cloning weights (kyutai/pocket-tts) cannot be downloaded, the
  package silently falls back to the weights without voice cloning; then only
  the preset voices work and a path to your own audio fails at load time.
"""

from __future__ import annotations

from pathlib import Path

from pocket_tts import TTSModel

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

NAME = "pocket_tts"

ISO_TO_CONFIG = {
    "en": "english", "fr": "french", "de": "german", "es": "spanish",
    "it": "italian", "pt": "portuguese", "nl": "dutch",
}  # fmt: skip


@register("tts", NAME)
class PocketTTS:
    def __init__(
        self,
        language: str = "en",
        config: str | None = None,
        voice: str = "alba",
        temperature: float | None = None,
        eos_threshold: float | None = None,
        quantize: bool = False,
        seed: int | None = 0,
        device: str = "cpu",
    ) -> None:
        """
        language: the ISO code this instance speaks; picks config/<language>.yaml.
        config: instead of the language default, a packaged config name
            ("french_24l", "english_2026-09") or a YAML path / hf:// URL.
        voice: a preset ("alba", "marius", "javert", "jean", "anna", "vera",
            "fantine", ...), a .safetensors voice state, or an audio file / URL
            to clone (needs the gated voice-cloning weights).
        temperature, eos_threshold: None keeps the checkpoint's defaults.
        seed: reseeds torch before every call; None leaves the RNG alone.
        """
        stem = map_language(NAME, language, ISO_TO_CONFIG)
        self._language = {normalize_code(language): stem}
        if config is None:
            load = {"language": stem}
        elif config.endswith((".yaml", ".yml")) or "/" in config:
            load = {"config": config}
        else:
            load = {"language": config}
        self._model = TTSModel.load_model(
            **load, temp=temperature, eos_threshold=eos_threshold, quantize=quantize
        )
        if device != "cpu":
            self._model = self._model.to(device)
        self.sample_rate = int(self._model.sample_rate)
        voice_arg = Path(voice) if Path(voice).is_file() else voice
        self._voice_state = self._model.get_state_for_audio_prompt(voice_arg)
        self._seed = seed

    def synthesize(self, text: str, language: str) -> Audio:
        map_language(NAME, language, self._language)
        if is_blank(text):
            return empty_audio(self.sample_rate)
        seed_everything(self._seed)
        # generate_audio runs under torch.no_grad itself; copy_state keeps the voice reusable.
        samples = self._model.generate_audio(self._voice_state, text, copy_state=True)
        return to_audio(NAME, samples, self.sample_rate)
