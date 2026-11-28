"""Every backend configuration the benchmark measures, and how to build it.

Only configurations verified on real weights (docs/*-backends.md, and re-checked in the
benchmark environments by `bench.py verify`) are listed. Language support:
  - ASR adapters do not validate languages, so `asr_langs` is declared here from the model
    cards (Whisper: 99 languages; Parakeet TDT v3: 25 European; the Darija fine-tunes: ary).
  - MT and TTS support is probed from the adapters themselves (`bench.py coverage`):
    an adapter that raises ValueError for a language does not support it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.common import CACHE, ROOT

DARIJA_REF = {
    "reference_audio": str(ROOT / "sample.wav"),
    "reference_text": (ROOT / "data" / "darija_ref.txt").read_text(encoding="utf-8").strip(),
}
WHISPER_LANGS = ("en", "fr", "pt", "ja", "zh", "it", "es", "ru")
PARAKEET_LANGS = ("en", "fr", "pt", "it", "es", "ru")


@dataclass(frozen=True)
class Backend:
    id: str
    stage: str  # asr | mt | tts
    name: str  # registry name
    params: dict[str, Any] = field(default_factory=dict)
    env: str = "bench"
    models: tuple[str, ...] = ()
    licence: str = ""
    non_commercial: bool = False
    asr_langs: tuple[str, ...] = ()
    per_language: str | None = None
    """TTS backends that fix the language at load time: the param that takes it."""
    runtime: str = "torch"  # torch | mlx | ctranslate2 | onnx
    mlx_cache_cap: bool = True
    """False only for the uncapped Qwen3-TTS comparison run (see MLX_CACHE_LIMIT)."""

    def params_for(self, language: str | None = None) -> dict[str, Any]:
        params = dict(self.params)
        if self.per_language and language:
            params[self.per_language] = language
        return params


ASR = [
    Backend("faster-whisper-small", "asr", "faster_whisper", {"model": "small"},
            models=("Systran/faster-whisper-small",), licence="MIT",
            asr_langs=WHISPER_LANGS, runtime="ctranslate2"),
    Backend("mlx-whisper-turbo", "asr", "mlx_stt",
            {"model": "mlx-community/whisper-large-v3-turbo", "generate_kwargs": {"temperature": 0.0}},
            models=("mlx-community/whisper-large-v3-turbo",), licence="MIT",
            asr_langs=WHISPER_LANGS, runtime="mlx"),
    Backend("mlx-parakeet-v3", "asr", "mlx_stt",
            {"model": "mlx-community/parakeet-tdt-0.6b-v3", "pass_language": False},
            models=("mlx-community/parakeet-tdt-0.6b-v3",), licence="CC-BY-4.0",
            asr_langs=PARAKEET_LANGS, runtime="mlx"),
    Backend("mlx-moulsot", "asr", "mlx_stt",
            {"model": "atlasia/moulsot.v0.3", "pass_language": False},
            models=("atlasia/moulsot.v0.3",), licence="see model card",
            asr_langs=("ary",), runtime="mlx"),
    Backend("mlx-fihria-0.6b", "asr", "mlx_stt",
            {"model": "fihriaLab/fihrIA-ASR-0.6B", "pass_language": False},
            models=("fihriaLab/fihrIA-ASR-0.6B",), licence="see model card",
            asr_langs=("ary",), runtime="mlx"),
    Backend("mlx-fihria-1.7b", "asr", "mlx_stt",
            {"model": "fihriaLab/fihrIA-ASR-1.7B", "pass_language": False},
            models=("fihriaLab/fihrIA-ASR-1.7B",), licence="see model card",
            asr_langs=("ary",), runtime="mlx"),
]  # fmt: skip

MT = [
    Backend(
        "nllb-600m",
        "mt",
        "nllb",
        {},
        models=("facebook/nllb-200-distilled-600M",),
        licence="CC-BY-NC-4.0",
        non_commercial=True,
    ),
    Backend(
        "terjman-large",
        "mt",
        "marian",
        {},
        models=("atlasia/Terjman-Large-v2.0",),
        licence="CC-BY-NC-4.0",
        non_commercial=True,
    ),
    Backend(
        "hy-mt3-1.8b",
        "mt",
        "prompted_lm",
        {},
        models=("tencent/Hy-MT3-1.8B",),
        licence="Apache-2.0",
    ),
    Backend(
        "translategemma-4b",
        "mt",
        "translategemma",
        {},
        models=("google/translategemma-4b-it",),
        licence="Gemma Terms of Use",
    ),
    Backend(
        "atlas-chat-2b",
        "mt",
        "prompted_lm",
        {"model": "MBZUAI-Paris/Atlas-Chat-2B"},
        models=("MBZUAI-Paris/Atlas-Chat-2B",),
        licence="Gemma Terms of Use",
    ),
]

TTS = [
    Backend("kokoro", "tts", "kokoro", {"device": "cpu"}, models=("hexgrad/Kokoro-82M",),
            licence="Apache-2.0"),
    Backend("kittentts-mini-0.8", "tts", "kittentts", {}, models=("KittenML/kitten-tts-mini-0.8",),
            licence="Apache-2.0", runtime="onnx"),
    Backend("kittentts-2-mini", "tts", "kittentts", {"model": "KittenML/kitten-tts-2-mini"},
            models=("KittenML/kitten-tts-2-mini",), licence="Apache-2.0", runtime="onnx"),
    Backend("pocket-tts", "tts", "pocket_tts", {}, models=("kyutai/pocket-tts",),
            licence="CC-BY-4.0", per_language="language"),
    Backend("mms-tts", "tts", "mms_tts", {"device": "mps"}, models=("facebook/mms-tts-*",),
            licence="CC-BY-NC-4.0", non_commercial=True, per_language="language"),
    Backend("qwen3-tts-mlx", "tts", "mlx_tts", {}, models=("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",),
            licence="Apache-2.0", runtime="mlx"),
    Backend("qwen3-tts-mlx-uncapped", "tts", "mlx_tts", {},
            models=("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",), licence="Apache-2.0", runtime="mlx",
            mlx_cache_cap=False),
    Backend("phonon-31m", "tts", "phonon", {}, models=("gradium/phonon-31m-en",),
            licence="Apache-2.0", per_language="language"),
    Backend("chattts", "tts", "chattts", {}, models=("2Noise/ChatTTS",), licence="CC-BY-NC-4.0",
            non_commercial=True),
    Backend("omnivoice", "tts", "omnivoice", {"device": "mps"}, models=("k2-fsa/OmniVoice",),
            licence="CC-BY-NC (weights)", non_commercial=True),
    Backend("omnivoice-clone-ary", "tts", "omnivoice", {"device": "mps", **DARIJA_REF},
            models=("k2-fsa/OmniVoice",), licence="CC-BY-NC (weights)", non_commercial=True),
    Backend("irodori-tts", "tts", "irodori_tts", {},
            models=("Aratako/Irodori-TTS-v4.1-Small-MF", "Aratako/Semantic-DACVAE-Japanese-32dim"),
            licence="MIT"),
    Backend("habibi-specialized", "tts", "habibi", DARIJA_REF, env="bench-habibi",
            models=("SWivid/Habibi-TTS",), licence="Apache-2.0 per card body; repo metadata "
            "CC-BY-NC-SA-4.0", non_commercial=True),
    Backend("habibi-unified", "tts", "habibi",
            {"checkpoint": "Unified", "dialect": "MAR", **DARIJA_REF}, env="bench-habibi",
            models=("SWivid/Habibi-TTS",), licence="CC-BY-NC-SA-4.0", non_commercial=True),
]  # fmt: skip

UNVERIFIED = {
    "lightning-whisper-mlx": "contract tests never passed here (docs/asr-backends.md)",
}
"""Backends left out of the benchmark: no passing slow contract test on this machine."""

MLX_CACHE_LIMIT = 1 << 30
"""Harness-side cap on MLX's buffer cache (mx.set_cache_limit, 1 GiB), set in every worker
process before any model loads. MLX otherwise keeps freed Metal buffers for reuse, which
pushed Qwen3-TTS to a 13.8 GB footprint in the pilot. Not a change to any adapter."""

ALL = {b.id: b for b in (*ASR, *MT, *TTS)}


def revision(model_id: str) -> str | None:
    """The cached snapshot hash of a Hugging Face model (what was actually measured)."""
    ref = Path(CACHE) / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def size_bytes(model_id: str) -> int:
    """Bytes of the cached snapshot (following links), for memory estimates."""
    snap = Path(CACHE) / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not snap.exists():
        return 0
    total = 0
    for path in snap.rglob("*"):
        if path.is_file():
            total += path.stat().st_size  # stat follows the symlink into blobs/
    return total
