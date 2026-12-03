"""Input level normalization (AGC) in front of the VAD and ASR.

Why it exists: the test set's English FLEURS clips peak at -40 dBFS while some
Japanese ones clip at 0 dBFS, and laptop microphones vary as much. At -54 dBFS
RMS, Silero reports 0.2-0.4 for clear speech, so onsets are confirmed a second
late, and the ASR window then starts mid-word, where Parakeet returns nothing.
Normalizing the level first fixed both (docs/streaming_design.md, "Findings").

The gain follows a speech-level envelope: fast attack, slow release, frozen
below a noise gate (so silence does not slowly crank the gain up), clamped
to [min_gain, max_gain], and interpolated across each frame (no zipper noise).
"""

from __future__ import annotations

import numpy as np


def db_to_lin(db: float) -> float:
    return float(10 ** (db / 20))


class AutomaticGain:
    def __init__(
        self,
        sample_rate: int,
        target_dbfs: float = -26.0,
        max_gain_db: float = 30.0,
        min_gain_db: float = -12.0,
        noise_gate_dbfs: float = -65.0,
        release_s: float = 3.0,
    ) -> None:
        self.target = db_to_lin(target_dbfs)
        self.max_gain = db_to_lin(max_gain_db)
        self.min_gain = db_to_lin(min_gain_db)
        self.gate = db_to_lin(noise_gate_dbfs)
        self.release_s = release_s
        self.sample_rate = sample_rate
        self.reset()

    def reset(self) -> None:
        self.level = (
            self.target / self.max_gain
        )  # start at full gain: quiet first words still count
        self.gain = self.max_gain

    def process(self, frame: np.ndarray) -> np.ndarray:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)))) if len(frame) else 0.0
        if rms > self.gate:
            if rms > self.level:
                self.level = rms  # attack: immediately
            else:
                alpha = np.exp(-len(frame) / (self.release_s * self.sample_rate))
                self.level = alpha * self.level + (1 - alpha) * rms
        new_gain = float(np.clip(self.target / max(self.level, 1e-9), self.min_gain, self.max_gain))
        ramp = np.linspace(self.gain, new_gain, len(frame), dtype=np.float32)
        self.gain = new_gain
        return np.clip(frame * ramp, -1.0, 1.0).astype(np.float32)

    @property
    def gain_db(self) -> float:
        return float(20 * np.log10(self.gain))


def time_stretch(samples: np.ndarray, rate: float, sample_rate: int) -> np.ndarray:
    """Pitch-preserving tempo change by WSOLA. rate 1.2 = 20 % faster (shorter).

    Waveform-similarity overlap-add: output frames are taken from around the
    nominal input position, shifted (within +-10 ms) to where the waveform best
    continues the previous frame, then overlap-added with a Hann window. Good
    enough for speech at rates up to ~1.3; above that, syllables get eaten.
    """
    if abs(rate - 1.0) < 1e-3 or len(samples) < sample_rate // 10:
        return np.asarray(samples, dtype=np.float32)
    x = np.asarray(samples, dtype=np.float32)
    frame = int(0.03 * sample_rate)
    hop_out = frame // 2
    hop_in = hop_out * rate
    tol = int(0.01 * sample_rate)
    window = np.hanning(frame).astype(np.float32)
    n_out = int(len(x) / rate) + frame
    out = np.zeros(n_out, dtype=np.float32)
    norm = np.zeros(n_out, dtype=np.float32)
    out[:frame] += x[:frame] * window
    norm[:frame] += window
    prev = 0
    k = 1
    while True:
        nominal = int(round(k * hop_in))
        lo, hi = max(0, nominal - tol), nominal + tol
        if hi + frame > len(x) or prev + hop_out + frame > len(x):
            break
        target = x[prev + hop_out : prev + hop_out + frame]
        region = x[lo : hi + frame]
        scores = np.correlate(region, target, mode="valid")
        pos = lo + int(np.argmax(scores))
        o = k * hop_out
        if o + frame > n_out:
            break
        out[o : o + frame] += x[pos : pos + frame] * window
        norm[o : o + frame] += window
        prev = pos
        k += 1
    end = k * hop_out + hop_out
    # The tail after the last full frame: append it unstretched (a few ms), so nothing is cut.
    tail = x[prev + frame :]
    mask = norm > 1e-3
    out[mask] /= norm[mask]
    body = out[: min(end, (k - 1) * hop_out + frame)]
    return np.concatenate([body, tail]).astype(np.float32)
