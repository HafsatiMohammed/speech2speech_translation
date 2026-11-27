"""TTS backend: Habibi-TTS (dialectal Arabic, F5-TTS based) through the `habibi-tts` package.

Zero-shot: every call clones the voice of `reference_audio`, whose exact
transcript is `reference_text`. The checkpoint and the dialect are
constructor parameters:

- checkpoint "Specialized" (default): one model per dialect, trained on that
  dialect only: SWivid/Habibi-TTS/Specialized/<dialect>/. Available for MSA,
  SAU, UAE, ALG, IRQ, EGY, MAR.
- checkpoint "Unified": one model for every dialect (SWivid/Habibi-TTS/Unified/);
  the dialect is given to it as an id token wrapped around the text. Also
  covers OMN, TUN, LEV, SDN, LBY and UNK (infer from the reference).

Licences (model card, SWivid/Habibi-TTS): Unified, SAU and UAE are
CC-BY-NC-SA-4.0; ALG, EGY, IRQ, MAR and MSA are Apache-2.0. The repo
metadata says cc-by-nc-sa-4.0 for all of it.

An instance speaks one dialect; `synthesize` accepts that dialect's ISO
639-3 code (MAR: "ary"; see DIALECT_TO_ISO).

Quirks absorbed here:
- Upstream's CLI and eval scripts cannot select Specialized MAR: their
  dialect lists repeat "IRQ" where "MAR" belongs. The adapter resolves the
  checkpoint itself from the files on the Hub.
- The non-streaming `infer_batch_process` synthesizes text chunks in a
  ThreadPoolExecutor. The adapter uses its sequential streaming=True path
  instead and joins the pieces (so chunk boundaries are not cross-faded).
- F5 flow matching samples noise from the global torch RNG: seeded per call.
- Inputs under 10 bytes are spoken at speed 0.3 by the library (its guard
  against too-short durations); `speed` does not override that.
- The reference is clipped to about 12 s and converted once, in the
  constructor (`preprocess_ref_audio_text`).
"""

from __future__ import annotations

from pathlib import Path

import f5_tts
import torchaudio
from f5_tts.infer.utils_infer import load_model, load_vocoder, preprocess_ref_audio_text
from habibi_tts.infer.utils_infer import chunk_text, infer_batch_process
from habibi_tts.infer.utils_infer import device as default_device
from habibi_tts.model.utils import dialect_id_map
from huggingface_hub import hf_hub_download
from hydra.utils import get_class
from omegaconf import OmegaConf

from s2st.backends._tts import (
    concat_audio,
    empty_audio,
    is_blank,
    map_language,
    seed_everything,
)
from s2st.registry import register
from s2st.types import Audio

NAME = "habibi"
REPO = "SWivid/Habibi-TTS"

# Dialect -> the ISO 639-3 codes a pipeline config would use for it.
DIALECT_TO_ISO = {
    "MSA": ("ar", "arb"), "SAU": ("ars", "acw"), "UAE": ("afb",), "ALG": ("arq",),
    "IRQ": ("acm",), "EGY": ("arz",), "MAR": ("ary",), "OMN": ("acx",), "TUN": ("aeb",),
    "LEV": ("apc", "ajp"), "SDN": ("apd",), "LBY": ("ayl",), "UNK": ("ar",),
}  # fmt: skip
# Training steps of the published Specialized checkpoints (file model_<steps>.safetensors).
SPECIALIZED_STEPS = {
    "MSA": 200_000, "SAU": 200_000, "UAE": 100_000, "ALG": 100_000, "IRQ": 100_000,
    "EGY": 100_000, "MAR": 100_000,
}  # fmt: skip
UNIFIED_STEPS = 200_000


def checkpoint_files(checkpoint: str, dialect: str) -> tuple[str, str]:
    """-> (weights, vocab) paths inside the Hub repo."""
    if checkpoint == "Unified":
        return f"Unified/model_{UNIFIED_STEPS}.safetensors", "Unified/vocab.txt"
    if checkpoint == "Specialized":
        if dialect not in SPECIALIZED_STEPS:
            raise ValueError(
                f"habibi: no Specialized checkpoint for {dialect!r}; "
                f"available: {', '.join(SPECIALIZED_STEPS)} (or use checkpoint: Unified)"
            )
        folder = f"Specialized/{dialect}"
        return f"{folder}/model_{SPECIALIZED_STEPS[dialect]}.safetensors", f"{folder}/vocab.txt"
    raise ValueError(f"habibi: checkpoint must be 'Specialized' or 'Unified', got {checkpoint!r}")


@register("tts", NAME)
class HabibiTTS:
    sample_rate = 24_000

    def __init__(
        self,
        reference_audio: str,
        reference_text: str,
        checkpoint: str = "Specialized",
        dialect: str = "MAR",
        revision: str | None = None,
        nfe_step: int = 32,
        cfg_strength: float = 2.0,
        speed: float = 1.0,
        seed: int | None = 0,
        device: str = "auto",
    ) -> None:
        """
        reference_audio, reference_text: a short clip in the target dialect and
            its exact transcript. Both required (zero-shot model).
        checkpoint: "Specialized" or "Unified".
        dialect: MSA, SAU, UAE, ALG, IRQ, EGY, MAR (both checkpoints), or
            OMN, TUN, LEV, SDN, LBY, UNK (Unified only).
        device: "auto" (cuda, xpu, mps, cpu, in that order), or one of those.
        """
        dialect = dialect.upper()
        if dialect not in dialect_id_map:
            raise ValueError(
                f"habibi: unknown dialect {dialect!r}; known: {', '.join(dialect_id_map)}"
            )
        if not reference_text or not reference_text.strip():
            raise ValueError("habibi: reference_text is required (the reference's transcript)")
        weights, vocab = checkpoint_files(checkpoint, dialect)
        self._device = default_device if device == "auto" else device
        # f5_tts is a namespace package: no __file__, so locate it by __path__.
        f5_root = Path(next(iter(f5_tts.__path__)))
        config = OmegaConf.load(str(f5_root / "configs" / "F5TTS_v1_Base.yaml"))
        self._mel = config.model.mel_spec.mel_spec_type
        self._model = load_model(
            get_class(f"f5_tts.model.{config.model.backbone}"),
            config.model.arch,
            hf_hub_download(REPO, weights, revision=revision),
            mel_spec_type=self._mel,
            vocab_file=hf_hub_download(REPO, vocab, revision=revision),
            device=self._device,
        )
        self._vocoder = load_vocoder(vocoder_name=self._mel, device=self._device)
        ref_path, self._ref_text = preprocess_ref_audio_text(
            str(reference_audio), reference_text, show_info=lambda *_: None
        )
        self._ref_audio = torchaudio.load(ref_path)
        self._dialect_id = dialect_id_map[dialect] if checkpoint == "Unified" else None
        self._languages = {code: dialect for code in DIALECT_TO_ISO[dialect]}
        self._steps, self._cfg, self._speed, self._seed = nfe_step, cfg_strength, speed, seed

    def _chunks(self, text: str) -> list[str]:
        """The library's own chunk size: bytes per second of reference, times the time left."""
        audio, sr = self._ref_audio
        ref_seconds = audio.shape[-1] / sr
        bytes_per_second = len(self._ref_text.encode("utf-8")) / ref_seconds
        return chunk_text(text, max_chars=int(bytes_per_second * (22 - ref_seconds) * self._speed))

    def synthesize(self, text: str, language: str) -> Audio:
        map_language(NAME, language, self._languages)
        if is_blank(text):
            return empty_audio(self.sample_rate)
        seed_everything(self._seed)
        pieces = infer_batch_process(
            self._ref_audio,
            self._ref_text,
            self._chunks(text.strip()),
            self._model,
            self._vocoder,
            mel_spec_type=self._mel,
            progress=None,
            nfe_step=self._steps,
            cfg_strength=self._cfg,
            speed=self._speed,
            device=self._device,
            streaming=True,  # sequential; the non-streaming path uses a thread pool
            dialect_id=self._dialect_id,
        )
        return concat_audio(NAME, (wave for wave, _rate in pieces), self.sample_rate)
