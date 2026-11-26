"""Audio I/O and resampling. The file format stops here; inside, it is all `Audio`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from s2st.types import Audio


def load_audio(path: str | Path) -> Audio:
    """Read any libsndfile format, downmix to mono."""
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return Audio(np.ascontiguousarray(samples.mean(axis=1), dtype=np.float32), sample_rate)


def save_wav(path: str | Path, audio: Audio) -> None:
    sf.write(str(path), audio.samples, audio.sample_rate, subtype="PCM_16")


def resample(audio: Audio, sample_rate: int) -> Audio:
    if audio.sample_rate == sample_rate:
        return audio
    out = soxr.resample(audio.samples, audio.sample_rate, sample_rate)
    return Audio(np.ascontiguousarray(out, dtype=np.float32), sample_rate)


def tone(
    duration_s: float, sample_rate: int = 16_000, freq_hz: float = 220.0, amplitude: float = 0.2
) -> Audio:
    """A sine burst. Stands in for speech wherever the content does not matter."""
    t = np.arange(round(duration_s * sample_rate), dtype=np.float32) / sample_rate
    return Audio((amplitude * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32), sample_rate)
