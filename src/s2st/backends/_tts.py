"""Helpers shared by the real TTS adapters. Not a backend (leading underscore).

Every adapter follows the same four rules, and they live here so they are
written once:

- blank text never reaches a model (`is_blank`, `empty_audio`);
- the pipeline's ISO 639-1/3 code is mapped to what the library wants, and an
  unsupported code is a ValueError that names the backend (`map_language`);
- whatever the library returns (numpy, torch, mlx, a list, int16 PCM, stereo)
  becomes mono float32, clipped to [-1, 1], never rescaled (`to_audio`);
- seeding, for the libraries that sample (`seed_everything`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, TypeVar

import numpy as np

from s2st.types import Audio

T = TypeVar("T")


def is_blank(text: str) -> bool:
    return not text or not text.strip()


def empty_audio(sample_rate: int) -> Audio:
    return Audio(np.zeros(0, dtype=np.float32), sample_rate)


def normalize_code(language: str) -> str:
    """'EN', 'en-US', 'en_GB' -> 'en'. The region is dropped; the adapter picks the variant."""
    return language.strip().lower().replace("_", "-").split("-")[0]


def map_language(backend: str, language: str, mapping: Mapping[str, T]) -> T:
    """Look `language` up in `mapping` (keys are ISO codes), or raise a ValueError naming both."""
    code = normalize_code(language)
    if code in mapping:
        return mapping[code]
    supported = ", ".join(sorted(mapping))
    raise ValueError(
        f"tts backend {backend!r} does not support language {language!r}; supported: {supported}"
    )


def _as_numpy(samples: Any) -> np.ndarray:
    if isinstance(samples, np.ndarray):
        return samples
    if hasattr(samples, "detach"):  # torch.Tensor
        samples = samples.detach()
        if hasattr(samples, "float") and str(getattr(samples, "dtype", "")) == "torch.bfloat16":
            samples = samples.float()
        return samples.cpu().numpy()
    if type(samples).__module__.startswith("mlx"):  # numpy cannot read bfloat16 mlx arrays
        import mlx.core as mx

        samples = samples.astype(mx.float32)
    return np.asarray(samples)  # mlx.core.array, list, memoryview, ...


def to_mono_float32(backend: str, samples: Any) -> np.ndarray:
    """Any waveform -> 1-D float32 in [-1, 1].

    Integer PCM is scaled by its full range (int16 / 32768). 2-D input is
    treated as (channels, samples) or (samples, channels), whichever axis is
    shorter is the channel axis, and is averaged. Values beyond [-1, 1] are
    clipped, not rescaled, so a loud model stays loud and a quiet one quiet.
    Non-finite samples are a model failure and raise RuntimeError.
    """
    array = _as_numpy(samples)
    if np.issubdtype(array.dtype, np.integer):
        array = array.astype(np.float32) / float(np.iinfo(array.dtype).max + 1)
    array = np.asarray(array, dtype=np.float32)
    array = np.squeeze(array)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim == 2:
        channel_axis = 0 if array.shape[0] <= array.shape[1] else 1
        array = array.mean(axis=channel_axis, dtype=np.float32)
    if array.ndim != 1:
        raise RuntimeError(f"tts backend {backend!r} returned audio of shape {array.shape}")
    if not np.isfinite(array).all():
        raise RuntimeError(f"tts backend {backend!r} produced non-finite samples (NaN or inf)")
    return np.ascontiguousarray(np.clip(array, -1.0, 1.0), dtype=np.float32)


def to_audio(backend: str, samples: Any, sample_rate: int) -> Audio:
    return Audio(to_mono_float32(backend, samples), sample_rate)


def concat_audio(backend: str, pieces: Iterable[Any], sample_rate: int) -> Audio:
    """Consume a generator of waveform pieces fully and join them. No pieces -> empty audio."""
    arrays = [to_mono_float32(backend, p) for p in pieces if p is not None]
    arrays = [a for a in arrays if a.size]
    if not arrays:
        return empty_audio(sample_rate)
    return Audio(np.concatenate(arrays), sample_rate)


def seed_everything(seed: int | None) -> None:
    """Seed Python, numpy and, when installed, torch and mlx. None leaves them alone."""
    if seed is None:
        return
    import random
    import sys

    random.seed(seed)
    np.random.seed(seed % 2**32)
    if "torch" in sys.modules or _importable("torch"):
        import torch

        torch.manual_seed(seed)
    if "mlx.core" in sys.modules:
        sys.modules["mlx.core"].random.seed(seed)


def _importable(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False
