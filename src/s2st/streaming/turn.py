"""Turn-end detection: is the speaker done, or only pausing?

Silence alone cannot tell "I think... [pause] ...that we should go" from the
end of a sentence. Smart Turn (pipecat-ai/smart-turn-v3, BSD-2) is a small
audio classifier (Whisper-tiny encoder + linear head, 8 MB int8 ONNX, about
10 ms on CPU) trained on 23 languages to answer exactly that, from the
waveform: intonation, filler words, an unfinished clause.

The segmenter calls a `TurnDetector` once per pause, when the pause reaches
`turn.speculate_after_ms`; see `Segmenter` and docs/streaming_design.md
("Speculative turns").

The Whisper log-mel front end is reimplemented in numpy (no transformers or
torch dependency for the streaming extra); a test checks it against
`transformers.WhisperFeatureExtractor` when that is installed.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger("s2st.streaming.turn")

TURN_SAMPLE_RATE = 16_000
SMART_TURN_REPO = "pipecat-ai/smart-turn-v3"
SMART_TURN_FILE = "smart-turn-v3.2-cpu.onnx"


@runtime_checkable
class TurnDetector(Protocol):
    def __call__(self, audio: np.ndarray) -> float:
        """Probability in [0, 1] that the turn is complete, from 16 kHz mono audio that
        ends at the current instant (the pause included)."""
        ...


# --- Whisper features (numpy) ------------------------------------------------------------

_N_FFT = 400
_HOP = 160
_N_MELS = 80


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    """Slaney mel scale: linear below 1 kHz, logarithmic above."""
    f = np.asarray(f, dtype=np.float64)
    mel = 3.0 * f / 200.0
    log_part = 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) * (27.0 / np.log(6.4))
    return np.where(f >= 1000.0, log_part, mel)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    f = 200.0 * m / 3.0
    log_part = 1000.0 * np.exp(np.log(6.4) * (m - 15.0) / 27.0)
    return np.where(m >= 15.0, log_part, f)


@lru_cache(maxsize=1)
def _mel_filters() -> np.ndarray:
    """(n_freqs, n_mels) slaney-normalized triangular filters, 0 to 8 kHz (Whisper's)."""
    n_freqs = _N_FFT // 2 + 1
    fft_freqs = np.linspace(0, TURN_SAMPLE_RATE // 2, n_freqs)
    mels = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), _N_MELS + 2)
    filter_freqs = _mel_to_hz(mels)
    diff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (filter_freqs[2 : _N_MELS + 2] - filter_freqs[:_N_MELS])
    return fb * enorm[None, :]


def whisper_features(audio: np.ndarray, seconds: int = 8) -> np.ndarray:
    """(1, 80, 100*seconds) float32 log-mel features, as Smart Turn's inference.py builds them:
    keep the last `seconds`, left-pad with zeros, zero-mean/unit-variance normalize,
    then Whisper's log-mel spectrogram."""
    n = seconds * TURN_SAMPLE_RATE
    x = np.asarray(audio, dtype=np.float64)[-n:]
    if len(x) < n:
        x = np.concatenate([np.zeros(n - len(x)), x])
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    x = np.pad(x, _N_FFT // 2, mode="reflect")
    window = np.hanning(_N_FFT + 1)[:-1]  # periodic Hann
    n_frames = 1 + (len(x) - _N_FFT) // _HOP
    idx = np.arange(_N_FFT)[None, :] + _HOP * np.arange(n_frames)[:, None]
    power = np.abs(np.fft.rfft(x[idx] * window, axis=1)) ** 2  # (frames, freqs)
    mel = power[:-1] @ _mel_filters()  # Whisper drops the last frame
    log_spec = np.log10(np.maximum(mel, 1e-10)).T  # (mels, frames)
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)[None]


# --- Smart Turn ---------------------------------------------------------------------------


def find_smart_turn_model(explicit: str | os.PathLike | None = None) -> Path:
    """The explicit path, $SMART_TURN_ONNX, or the Hugging Face cache (downloaded once)."""
    for candidate in (explicit, os.environ.get("SMART_TURN_ONNX")):
        if candidate:
            path = Path(candidate)
            if not path.is_file():
                raise FileNotFoundError(f"Smart Turn model not found at {path}")
            return path
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(SMART_TURN_REPO, SMART_TURN_FILE))


class SmartTurnDetector:
    """Smart Turn v3 through ONNX Runtime. Stateless; called from the VAD thread only."""

    window_s = 8

    def __init__(self, model_path: str | None = None, num_threads: int = 1) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = num_threads
        self.model_path = find_smart_turn_model(model_path)
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def __call__(self, audio: np.ndarray) -> float:
        features = whisper_features(audio, self.window_s)
        out = self._session.run(None, {"input_features": features})[0]
        return float(out.reshape(-1)[0])  # the graph already applies the sigmoid


class FixedTurnDetector:
    """Deterministic stand-in for tests: a fixed probability, or one per call from a list."""

    def __init__(self, probabilities: float | list[float]) -> None:
        self._values = probabilities
        self.calls: list[int] = []  # length in samples of each audio it was given

    def __call__(self, audio: np.ndarray) -> float:
        self.calls.append(len(audio))
        if isinstance(self._values, list):
            i = min(len(self.calls) - 1, len(self._values) - 1)
            return self._values[i]
        return self._values
