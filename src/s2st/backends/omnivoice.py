"""TTS backend: k2-fsa/OmniVoice through the `omnivoice` package (600+ languages).

`generate(text, language=...)` takes OmniVoice's own language ids, which
are ISO 639-1/3 codes (omnivoice.utils.lang_map.LANG_IDS), so the pipeline's
code is passed through after a check. Moroccan Arabic is "ary".

Three voice modes, chosen by the constructor:
- reference_audio + reference_text: zero-shot clone (the prompt is encoded
  once, in the constructor);
- instruct: voice design from a description ("female, low pitch, british accent");
- neither: the model picks a voice; with a fixed seed it picks the same one.

Decoding is iterative masked prediction with random position selection, so
torch is seeded with `seed` before every call.

Quirks absorbed here:
- An unrecognized language is not an error in OmniVoice: it logs a warning
  and silently falls back to language-agnostic mode. The adapter checks the
  code against LANG_IDS first and raises.
- Without reference_text, OmniVoice would download and run Whisper to
  transcribe the reference. The adapter requires both or neither.
- On MPS the audio tokenizer runs on the CPU (the package moves it: its
  convolution has more than 65536 output channels).
"""

from __future__ import annotations

from typing import Any

import torch
from omnivoice import OmniVoice
from omnivoice.utils.lang_map import LANG_IDS

from s2st.backends._common import pick_device
from s2st.backends._tts import empty_audio, is_blank, normalize_code, seed_everything, to_audio
from s2st.registry import register
from s2st.types import Audio

NAME = "omnivoice"


@register("tts", NAME)
class OmniVoiceTTS:
    def __init__(
        self,
        model: str = "k2-fsa/OmniVoice",
        reference_audio: str | None = None,
        reference_text: str | None = None,
        instruct: str | None = None,
        num_step: int = 32,
        guidance_scale: float = 2.0,
        speed: float | None = None,
        normalize_text: bool = False,
        seed: int | None = 0,
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        """
        reference_audio, reference_text: a 3-10 s clip and its exact transcript.
        instruct: voice description, for voice design; not with a reference.
        num_step, guidance_scale: decoding steps and classifier-free guidance.
        speed: > 1 faster; None lets the model estimate duration.
        normalize_text: OmniVoice's number/date normalization (off by default upstream).
        device: "auto" (cuda, else cpu), "mps", "cpu", "cuda".
        dtype: "auto" (float16 on cuda/mps, float32 on cpu), "float16", "bfloat16", "float32".
        """
        if (reference_audio is None) != (reference_text is None):
            raise ValueError("omnivoice: give reference_audio and reference_text together")
        if instruct is not None and reference_audio is not None:
            raise ValueError(
                "omnivoice: instruct (voice design) cannot be combined with a reference"
            )
        resolved = pick_device(device)
        if dtype == "auto":
            dtype = "float32" if resolved == "cpu" else "float16"
        self._model = OmniVoice.from_pretrained(
            model, device_map=resolved, dtype=getattr(torch, dtype)
        )
        self.sample_rate = int(self._model.sampling_rate)
        self._kwargs: dict[str, Any] = {
            "num_step": num_step,
            "guidance_scale": guidance_scale,
            "normalize_text": normalize_text,
        }
        if speed is not None:
            self._kwargs["speed"] = speed
        if reference_audio is not None:
            self._kwargs["voice_clone_prompt"] = self._model.create_voice_clone_prompt(
                ref_audio=str(reference_audio), ref_text=reference_text
            )
        elif instruct is not None:
            self._kwargs["instruct"] = instruct
        self._seed = seed

    def synthesize(self, text: str, language: str) -> Audio:
        code = normalize_code(language)
        if code not in LANG_IDS:
            raise ValueError(
                f"tts backend {NAME!r} does not support language {language!r}; "
                f"supported ({len(LANG_IDS)}): {', '.join(sorted(LANG_IDS))}"
            )
        if is_blank(text):
            return empty_audio(self.sample_rate)
        seed_everything(self._seed)
        audios = self._model.generate(text=text, language=code, **self._kwargs)
        if not audios:
            return empty_audio(self.sample_rate)
        return to_audio(NAME, audios[0], self.sample_rate)
