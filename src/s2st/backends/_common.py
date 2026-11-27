"""Helpers shared by the real ASR adapters. Not a backend (leading underscore)."""

from __future__ import annotations

import numpy as np

from s2st.types import Audio

UNKNOWN_LANGUAGE = "und"


def checked_samples(audio: Audio, sample_rate: int) -> np.ndarray | None:
    """Enforce the ASR port's input rules.

    Raises ValueError on a sample-rate mismatch (backends never resample).
    Returns None for empty audio, so the caller can answer with an empty
    transcript instead of handing a zero-length array to a model.
    """
    if audio.sample_rate != sample_rate:
        raise ValueError(f"expected {sample_rate} Hz, got {audio.sample_rate} Hz")
    if len(audio.samples) == 0:
        return None
    return audio.samples


def pick_device(device: str) -> str:
    """Resolve "auto" to cuda when torch can see a GPU, else cpu."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def text_of(result: object) -> str:
    """Libraries return a str, an object with .text, or a dict with "text"."""
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        return str(result.get("text", "")).strip()
    return str(getattr(result, "text", result)).strip()
