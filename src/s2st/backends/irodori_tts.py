"""TTS backend: Irodori-TTS (Japanese flow matching) through its source package `irodori_tts`.

Not on PyPI. The `irodori-tts` extra lists what inference imports; the
package itself and its DACVAE codec are installed from pinned commits with
--no-deps (see src/test_asr_backends.sh and docs/tts-backends.md), because
descript-audiotools would otherwise downgrade protobuf and Irodori-TTS
declares its whole training stack.

Japanese only. A voice is described in a sentence (`caption`), cloned from a
clip (`reference_audio`, no transcript needed), both, or neither. With
neither, the voice comes from the sampling noise, which `seed` fixes, so the
same seed gives the same voice on every call.

Quirks absorbed here:
- `SamplingRequest(no_ref=...)` must be set explicitly when there is no
  reference clip, or the runtime looks for one.
- Hard limits the adapter cannot lift: text beyond the checkpoint's
  max_text_len (256 tokens) is cut by the tokenizer, and output is capped at
  `max_seconds` (30 s by default, a constructor param here).
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    default_runtime_device,
    download_hf_checkpoint,
)

from s2st.backends._tts import empty_audio, is_blank, map_language, to_audio
from s2st.registry import register
from s2st.types import Audio

NAME = "irodori_tts"
LANGUAGES = {"ja": "ja"}


@register("tts", NAME)
class IrodoriTTS:
    def __init__(
        self,
        model: str = "Aratako/Irodori-TTS-v4.1-Small-MF",
        caption: str | None = None,
        reference_audio: str | None = None,
        num_steps: int | None = None,
        max_seconds: float = 30.0,
        seed: int = 0,
        device: str = "auto",
        precision: str = "fp32",
    ) -> None:
        """
        model: a Hugging Face repo (or repo/subfolder) or a local .safetensors checkpoint.
        caption: Japanese description of the voice, e.g. "落ち着いた低い声の男性。".
        reference_audio: a clip to clone; no transcript needed.
        num_steps: sampling steps; None uses the checkpoint's recommendation.
        device: "auto" (the package's choice: cuda, xpu, mps, cpu), or one of those.
        """
        if reference_audio is not None and not Path(reference_audio).is_file():
            raise ValueError(f"irodori_tts: reference audio not found: {reference_audio}")
        resolved = default_runtime_device() if device == "auto" else device
        checkpoint = model if Path(model).is_file() else download_hf_checkpoint(model)
        self._runtime = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=checkpoint,
                model_device=resolved,
                codec_device=resolved,
                model_precision=precision,
            )
        )
        self._request = partial(
            SamplingRequest,
            caption=caption,
            ref_wav=reference_audio,
            no_ref=reference_audio is None,
            num_steps=num_steps,
            max_seconds=max_seconds,
            seed=seed,
        )
        self.sample_rate = int(self._runtime.codec.sample_rate)

    def synthesize(self, text: str, language: str) -> Audio:
        map_language(NAME, language, LANGUAGES)
        if is_blank(text):
            return empty_audio(self.sample_rate)
        result = self._runtime.synthesize(self._request(text=text))
        if int(result.sample_rate) != self.sample_rate:
            raise RuntimeError(
                f"irodori_tts: codec rate {result.sample_rate} != {self.sample_rate}"
            )
        return to_audio(NAME, result.audio, self.sample_rate)
