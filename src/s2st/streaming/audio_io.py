"""Audio in and out: sources, a stateful resampler, the playback buffer, sinks.

The rule for every audio callback here: copy, enqueue, return. No inference,
no allocation beyond the copy, no locks held for longer than a deque operation.
A callback that blocks makes the device drop audio (input) or click (output).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import soxr

from s2st.audio import load_audio

logger = logging.getLogger("s2st.streaming.audio")

Emit = Callable[[np.ndarray, int], None]
"""(mono float32 samples, sample_rate). Called from the source's own thread."""


class AudioSource(Protocol):
    sample_rate: int

    def start(self, emit: Emit, on_end: Callable[[], None]) -> None:
        """Begin delivering audio. `on_end` is called once if the source runs out."""
        ...

    def stop(self) -> None:
        """Stop delivering. After return, `emit` is not called again."""
        ...

    @property
    def level(self) -> float:
        """Recent RMS level in [0, 1], for meters. Cheap, lock-free."""
        ...


class StreamResampler:
    """Stateful resampling of a stream: no edge artefacts between chunks (soxr.ResampleStream)."""

    def __init__(self, in_rate: int, out_rate: int) -> None:
        self.in_rate, self.out_rate = in_rate, out_rate
        self._stream = (
            None
            if in_rate == out_rate
            else soxr.ResampleStream(in_rate, out_rate, 1, dtype="float32")
        )

    def process(self, samples: np.ndarray, last: bool = False) -> np.ndarray:
        if self._stream is None:
            return samples
        return self._stream.resample_chunk(
            np.ascontiguousarray(samples, dtype=np.float32), last=last
        )

    def flush(self) -> np.ndarray:
        return self.process(np.zeros(0, dtype=np.float32), last=True)


def _rms(samples: np.ndarray) -> float:
    if not len(samples):
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float32))))


# --- sources --------------------------------------------------------------------------------


class MicrophoneSource:
    """sounddevice InputStream. Mono at the device's native rate; resampling happens downstream."""

    def __init__(self, device: int | str | None = None, block_ms: int = 32) -> None:
        import sounddevice as sd

        self._sd = sd
        self.device = device
        info = sd.query_devices(device, "input")
        self.sample_rate = int(info["default_samplerate"])
        self.channels = 1 if info["max_input_channels"] >= 1 else 0
        if not self.channels:
            raise ValueError(f"device {info['name']!r} has no input channels")
        self.block = max(64, int(self.sample_rate * block_ms / 1000))
        self._stream = None
        self._level = 0.0
        self.overflows = 0

    @property
    def level(self) -> float:
        return self._level

    def start(self, emit: Emit, on_end: Callable[[], None]) -> None:
        rate = self.sample_rate

        def callback(indata, frames, time_info, status) -> None:  # audio thread
            if status.input_overflow:
                self.overflows += 1
            mono = indata[:, 0].copy()
            self._level = _rms(mono)
            emit(mono, rate)

        self._stream = self._sd.InputStream(
            device=self.device,
            channels=1,
            samplerate=rate,
            blocksize=self.block,
            dtype="float32",
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._level = 0.0


class WavFileSource:
    """Replays a file in blocks. realtime=True paces it like a microphone (the simulator).

    Pacing uses an absolute schedule (start + k * block), so per-block jitter
    does not accumulate into drift. `speed` > 1 replays faster than real time.
    `tail_silence_s` appends silence so the VAD sees the speaker stop.
    """

    def __init__(
        self,
        path: str | Path,
        block_ms: int = 32,
        realtime: bool = True,
        speed: float = 1.0,
        tail_silence_s: float = 1.0,
        lead_silence_s: float = 0.0,
    ) -> None:
        audio = load_audio(path)
        self.sample_rate = audio.sample_rate
        lead = np.zeros(int(lead_silence_s * audio.sample_rate), dtype=np.float32)
        tail = np.zeros(int(tail_silence_s * audio.sample_rate), dtype=np.float32)
        self.samples = np.concatenate([lead, audio.samples, tail])
        self.block = max(1, int(audio.sample_rate * block_ms / 1000))
        self.realtime = realtime
        self.speed = speed
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._level = 0.0

    @classmethod
    def from_array(cls, samples: np.ndarray, sample_rate: int, **kwargs) -> WavFileSource:
        self = cls.__new__(cls)
        block_ms = kwargs.pop("block_ms", 32)
        self.sample_rate = sample_rate
        tail = np.zeros(int(kwargs.pop("tail_silence_s", 1.0) * sample_rate), dtype=np.float32)
        self.samples = np.concatenate([np.asarray(samples, dtype=np.float32), tail])
        self.block = max(1, int(sample_rate * block_ms / 1000))
        self.realtime = kwargs.pop("realtime", True)
        self.speed = kwargs.pop("speed", 1.0)
        if kwargs:
            raise TypeError(f"unexpected arguments {sorted(kwargs)}")
        self._stop = threading.Event()
        self._thread = None
        self._level = 0.0
        return self

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate

    @property
    def level(self) -> float:
        return self._level

    def start(self, emit: Emit, on_end: Callable[[], None]) -> None:
        self._stop.clear()

        def run() -> None:
            t0 = time.monotonic()
            period = self.block / self.sample_rate / self.speed
            for k, i in enumerate(range(0, len(self.samples), self.block)):
                if self._stop.is_set():
                    return
                if self.realtime:
                    # Deliver block k when it would have finished arriving from a microphone.
                    delay = t0 + (k + 1) * period - time.monotonic()
                    if delay > 0 and self._stop.wait(delay):
                        return
                block = self.samples[i : i + self.block].copy()
                self._level = _rms(block)
                emit(block, self.sample_rate)
            self._level = 0.0
            if not self._stop.is_set():
                on_end()

        self._thread = threading.Thread(target=run, name="wav-source", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()
        self._thread = None


# --- playback -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlayedChunk:
    """Reported when the device starts playing a chunk (monotonic time)."""

    tag: object
    started_s: float
    duration_s: float


class PlaybackBuffer:
    """FIFO of synthesized audio, read by the output device callback in fixed blocks.

    - Chronological: chunks play in the order they were written, whole, never
      overlapping, never revised.
    - Prebuffer: after being idle, playback starts once `prebuffer_s` is
      queued, or once the first chunk has waited `prebuffer_s` (a short last
      phrase is not held forever).
    - Gaps: `gap_s` of silence between phrases that follow each other directly.
    - Underruns: the buffer ran dry while `upstream_busy()` said more audio was
      on the way. Running dry at the end of an utterance is not an underrun.

    Thread-safety: `write` from the playback worker, `read` from the device
    callback; one short lock around deque operations.
    """

    def __init__(
        self,
        sample_rate: int,
        prebuffer_s: float,
        gap_s: float = 0.0,
        upstream_busy: Callable[[], bool] = lambda: False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.sample_rate = sample_rate
        self.prebuffer = int(prebuffer_s * sample_rate)
        self.prebuffer_s = prebuffer_s
        self.gap = np.zeros(int(gap_s * sample_rate), dtype=np.float32)
        self._upstream_busy = upstream_busy
        self._clock = clock
        self._lock = threading.Lock()
        self._chunks: deque[tuple[np.ndarray, object]] = deque()
        self._offset = 0  # read position inside _chunks[0]
        self._queued = 0  # samples queued, excluding what was read from _chunks[0]
        self._playing = False
        self._first_write_at: float | None = None
        self._started: deque[PlayedChunk] = deque()
        self.underruns = 0
        self.played_samples = 0

    def write(self, samples: np.ndarray, tag: object = None) -> None:
        if not len(samples):
            return
        with self._lock:
            if self._queued and len(self.gap):
                self._chunks.append((self.gap, None))
                self._queued += len(self.gap)
            self._chunks.append((samples, tag))
            self._queued += len(samples)
            if self._first_write_at is None:
                self._first_write_at = self._clock()

    @property
    def buffered_s(self) -> float:
        return self._queued / self.sample_rate

    @property
    def playing(self) -> bool:
        return self._playing

    def read(self, n: int) -> np.ndarray:
        """Exactly n samples: audio if there is some, silence otherwise. Called by the device."""
        out = np.zeros(n, dtype=np.float32)
        with self._lock:
            if not self._playing:
                waited = self._first_write_at is not None and (
                    self._clock() - self._first_write_at >= self.prebuffer_s
                )
                if self._queued and (self._queued >= self.prebuffer or waited):
                    self._playing = True
                else:
                    return out
            filled = 0
            while filled < n and self._chunks:
                chunk, tag = self._chunks[0]
                if self._offset == 0 and tag is not None:
                    self._started.append(
                        PlayedChunk(
                            tag,
                            self._clock() + filled / self.sample_rate,
                            len(chunk) / self.sample_rate,
                        )
                    )
                take = min(n - filled, len(chunk) - self._offset)
                out[filled : filled + take] = chunk[self._offset : self._offset + take]
                filled += take
                self._offset += take
                self._queued -= take
                if self._offset == len(chunk):
                    self._chunks.popleft()
                    self._offset = 0
            self.played_samples += filled
            if not self._chunks:
                self._playing = False
                self._first_write_at = None
                if filled < n and self._upstream_busy():
                    self.underruns += 1
        return out

    def take_started(self) -> list[PlayedChunk]:
        with self._lock:
            items = list(self._started)
            self._started.clear()
        return items

    def clear(self) -> int:
        """Drop everything queued (cancel only). Returns the samples dropped."""
        with self._lock:
            dropped = self._queued
            self._chunks.clear()
            self._offset = self._queued = 0
            self._playing = False
            self._first_write_at = None
        return dropped


class AudioSink(Protocol):
    sample_rate: int

    def start(self, buffer: PlaybackBuffer) -> None: ...

    def stop(self) -> None: ...


class SoundDeviceSink:
    """Plays a PlaybackBuffer on an output device."""

    def __init__(self, device: int | str | None = None, block_ms: int = 20) -> None:
        import sounddevice as sd

        self._sd = sd
        self.device = device
        info = sd.query_devices(device, "output")
        self.sample_rate = int(info["default_samplerate"])
        self.channels = min(2, int(info["max_output_channels"]))
        if self.channels < 1:
            raise ValueError(f"device {info['name']!r} has no output channels")
        self.block = max(64, int(self.sample_rate * block_ms / 1000))
        self._stream = None

    def start(self, buffer: PlaybackBuffer) -> None:
        def callback(outdata, frames, time_info, status) -> None:  # audio thread
            block = buffer.read(frames)
            for ch in range(outdata.shape[1]):
                outdata[:, ch] = block

        self._stream = self._sd.OutputStream(
            device=self.device,
            channels=self.channels,
            samplerate=self.sample_rate,
            blocksize=self.block,
            dtype="float32",
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class RecordingSink:
    """A virtual output device: reads the buffer in real-time blocks and records what it heard.

    The recording keeps the silences, so it is what a listener would have
    heard, aligned with the input timeline (written by `s2st stream --output`).
    """

    def __init__(
        self, sample_rate: int = 24_000, block_ms: int = 20, realtime: bool = True
    ) -> None:
        self.sample_rate = sample_rate
        self.block = max(1, int(sample_rate * block_ms / 1000))
        self.realtime = realtime
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._blocks: list[np.ndarray] = []

    def start(self, buffer: PlaybackBuffer) -> None:
        self._stop.clear()
        self._blocks = []

        def run() -> None:
            t0 = time.monotonic()
            period = self.block / self.sample_rate
            k = 0
            while not self._stop.is_set():
                if self.realtime:
                    delay = t0 + (k + 1) * period - time.monotonic()
                    if delay > 0 and self._stop.wait(delay):
                        break
                elif not buffer.buffered_s:
                    # As fast as possible, but only while there is audio: an idle virtual
                    # device must not spin, nor record endless silence.
                    if self._stop.wait(0.005):
                        break
                    continue
                self._blocks.append(buffer.read(self.block))
                k += 1

        self._thread = threading.Thread(target=run, name="recording-sink", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._thread = None

    def recording(self) -> np.ndarray:
        return np.concatenate(self._blocks) if self._blocks else np.zeros(0, dtype=np.float32)


def list_devices() -> tuple[list[tuple[int, str]], list[tuple[int, str]], int | None, int | None]:
    """(inputs, outputs, default input index, default output index) as (index, name) pairs."""
    import sounddevice as sd

    devices = sd.query_devices()
    inputs = [(i, d["name"]) for i, d in enumerate(devices) if d["max_input_channels"] > 0]
    outputs = [(i, d["name"]) for i, d in enumerate(devices) if d["max_output_channels"] > 0]
    default_in, default_out = sd.default.device
    return (
        inputs,
        outputs,
        default_in if default_in is not None and default_in >= 0 else None,
        default_out if default_out is not None and default_out >= 0 else None,
    )


def apply_fades(samples: np.ndarray, sample_rate: int, fade_ms: float) -> np.ndarray:
    """Short linear fade-in/out so a chunk boundary never clicks. Returns a new array."""
    n = min(len(samples) // 2, int(sample_rate * fade_ms / 1000))
    out = np.array(samples, dtype=np.float32, copy=True)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    return out
