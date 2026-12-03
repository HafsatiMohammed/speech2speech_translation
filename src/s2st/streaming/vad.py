"""Voice activity detection: a frame classifier plus a pure segmentation state machine.

Two pieces, kept apart so each is testable alone:

- A *detector* maps one fixed-size frame to a speech probability and keeps
  whatever recurrent state it needs across frames (`SileroVAD`, `EnergyVAD`).
- The `Segmenter` turns probabilities into speech segments: onset confirmation,
  pre-roll, hysteresis, natural pauses, trailing padding, forced splits of
  long speech, and the final flush. It never looks at a model.

The segmenter forwards speech audio frame by frame while the user is still
speaking; it never waits for the end of an utterance.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import time
import urllib.request
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from s2st.streaming.config import TurnConfig, VADConfig
from s2st.streaming.messages import (
    EndpointReason,
    SpeechAudio,
    SpeechEnd,
    SpeechStart,
    TurnCandidate,
    TurnResumed,
    frozen_array,
)

logger = logging.getLogger("s2st.streaming.vad")

VAD_SAMPLE_RATE = 16_000


@runtime_checkable
class VoiceActivityDetector(Protocol):
    sample_rate: int
    frame_size: int

    def reset(self) -> None:
        """Forget all recurrent state. Called at the start of every session."""
        ...

    def __call__(self, frame: np.ndarray) -> float:
        """Speech probability in [0, 1] for exactly `frame_size` samples."""
        ...


# --- Silero -------------------------------------------------------------------------------

# Pinned release of snakers4/silero-vad, used only when no local copy is found.
SILERO_URL = "https://github.com/snakers4/silero-vad/raw/v6.2/src/silero_vad/data/silero_vad.onnx"


def find_silero_model(explicit: str | os.PathLike | None = None) -> Path:
    """Locate silero_vad.onnx without importing torch.

    Order: the explicit path, $SILERO_VAD_ONNX, an installed `silero-vad` package,
    the repo's .model-cache/silero/, the torch hub cache. Downloads into
    .model-cache/silero/ only if none of those exists (once; inference stays offline).
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("SILERO_VAD_ONNX"):
        candidates.append(Path(os.environ["SILERO_VAD_ONNX"]))
    spec = importlib.util.find_spec("silero_vad")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidates.append(Path(loc) / "data" / "silero_vad.onnx")
    cache = Path(__file__).resolve().parents[3] / ".model-cache" / "silero" / "silero_vad.onnx"
    candidates.append(cache)
    hub = Path.home() / ".cache/torch/hub/snakers4_silero-vad_master/src/silero_vad/data"
    candidates.append(hub / "silero_vad.onnx")
    for path in candidates:
        if path.is_file():
            return path
    if explicit:
        raise FileNotFoundError(f"Silero VAD model not found at {explicit}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    logger.warning("downloading Silero VAD (one time) from %s", SILERO_URL)
    urllib.request.urlretrieve(SILERO_URL, cache)  # noqa: S310 - fixed https URL
    return cache


class SileroVAD:
    """Silero VAD v5/v6 through ONNX Runtime, stateful, 512-sample frames at 16 kHz.

    Mirrors the official OnnxWrapper: the model sees each frame prefixed with
    the last 64 samples of the previous one, and its (2, 1, 128) recurrent
    state is carried from call to call. One instance per session thread.
    """

    sample_rate = VAD_SAMPLE_RATE
    frame_size = 512
    _context_size = 64

    def __init__(self, model_path: str | None = None, num_threads: int = 1) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = num_threads
        self.model_path = find_silero_model(model_path)
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(self.sample_rate, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        if frame.shape != (self.frame_size,):
            raise ValueError(f"Silero needs {self.frame_size} samples, got {frame.shape}")
        x = np.concatenate([self._context, frame.reshape(1, -1).astype(np.float32)], axis=1)
        out, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )
        self._context = x[:, -self._context_size :]
        return float(out[0, 0])


class EnergyVAD:
    """Deterministic RMS-threshold detector. For tests and for the fake pipeline only."""

    sample_rate = VAD_SAMPLE_RATE
    frame_size = 512

    def __init__(self, rms_threshold: float = 0.02) -> None:
        self.rms_threshold = rms_threshold

    def reset(self) -> None:
        pass

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        return 1.0 if rms >= self.rms_threshold else 0.0


# --- Segmenter ----------------------------------------------------------------------------

SegmentMessage = SpeechStart | SpeechAudio | SpeechEnd | TurnCandidate | TurnResumed


class Segmenter:
    """Probabilities -> SpeechStart / SpeechAudio / SpeechEnd, frame by frame.

    States: idle -> pending (onset seen, not yet min_speech) -> speech -> idle.

    - idle: frames go into a pre-roll ring buffer.
    - pending: frames are held; once min_speech_ms of speech frames has been
      seen, SpeechStart is emitted with the pre-roll and the held frames.
      If end_of_speech_ms of silence comes first, it was noise: back to idle.
    - speech: speech frames are forwarded at once. Silence frames are held
      while the pause is shorter than end_of_speech_ms; if speech resumes they
      are forwarded (a natural pause stays inside the segment), otherwise
      trailing_pad_ms of them are forwarded and SpeechEnd is emitted.
    - A segment reaching max_segment_s - split_search_s is split at its next
      quiet frame, or at max_segment_s if there is none: SpeechEnd(MAX_LENGTH)
      then SpeechStart(continuation=True). Nothing is dropped at a split.

    Hysteresis: a frame is speech at p >= threshold, silence at p < silence_threshold,
    and in between it extends whatever is happening (as in Silero's own iterator).

    Speculative turns (`turn.speculate`): when a pause reaches speculate_after_ms,
    the trailing pad is forwarded at once and a TurnCandidate follows it, so the
    stages below can compute the end of the segment ahead of time. The turn
    detector (Smart Turn), if given, is asked once at that point:
    P(complete) >= complete_threshold ends the segment right there (SpeechEnd
    carrying the turn id); below it, the pause must reach incomplete_end_ms
    instead of end_of_speech_ms. If speech resumes first, TurnResumed precedes
    the rest of the held pause frames: the turn is lost, nothing was played,
    and the segment goes on. No audio is dropped or sent twice either way.
    """

    def __init__(
        self,
        cfg: VADConfig,
        stream_id: str,
        frame_size: int = 512,
        sample_rate: int = VAD_SAMPLE_RATE,
        clock: Callable[[], float] = lambda: 0.0,
        threshold_boost: Callable[[], float] = lambda: 0.0,
        turn: TurnConfig | None = None,
        turn_detector: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        self.cfg = cfg
        self.stream_id = stream_id
        self.frame_size = frame_size
        self.sample_rate = sample_rate
        self._clock = clock
        self._boost = threshold_boost
        frame_ms = 1000.0 * frame_size / sample_rate
        self.frame_s = frame_size / sample_rate
        self._pre_roll_frames = math.ceil(cfg.pre_roll_ms / frame_ms)
        self._min_speech_frames = max(1, math.ceil(cfg.min_speech_ms / frame_ms))
        self._end_frames = max(1, math.ceil(cfg.end_of_speech_ms / frame_ms))
        self._pad_frames = math.ceil(cfg.trailing_pad_ms / frame_ms)
        self._max_frames = math.ceil(cfg.max_segment_s / self.frame_s)
        self._search_frames = math.ceil(cfg.split_search_s / self.frame_s)

        self.turn = turn if turn is not None and turn.speculate else None
        self._detector = turn_detector if self.turn is not None and self.turn.smart_turn else None
        self._spec_frames: int | None = None
        self._incomplete_frames = self._end_frames
        if self.turn is not None:
            spec = max(1, math.ceil(self.turn.speculate_after_ms / frame_ms))
            if spec < self._end_frames:  # otherwise the segment always ends first
                self._spec_frames = spec
            self._incomplete_frames = max(
                self._end_frames, math.ceil(self.turn.incomplete_end_ms / frame_ms)
            )
        self._end_target = self._end_frames  # silence frames that end the current pause
        self._pad_sent = 0  # pause frames already forwarded (the pad, at a candidate)
        self._turn_id = -1
        self._open_turn: int | None = None
        self._turn_probability: float | None = None
        self._turn_start_index = 0  # first frame of the turn (survives forced splits)
        self._recent: deque[tuple[int, np.ndarray]] = deque(
            maxlen=math.ceil(8.0 / self.frame_s) if self._detector is not None else 1
        )
        self.last_turn_inference_s = 0.0

        self._seq = 0
        self._segment_id = -1
        self._frame_index = 0  # frames consumed so far; audio time = index * frame_s
        self._state = "idle"
        self._ring: deque[np.ndarray] = deque(maxlen=max(self._pre_roll_frames, 1))
        self._held: list[np.ndarray] = []  # pending onset frames, or a pause in progress
        self._held_start_index = 0
        self._speech_frames = 0
        self._silence_run = 0
        self._segment_frames = 0
        self._segment_start_index = 0
        self.last_probability = 0.0
        self.onsets: list[float] = []  # audio time of each confirmed onset (first speech frame)

    # -- public ---------------------------------------------------------------------------

    @property
    def in_speech(self) -> bool:
        return self._state == "speech"

    def push(self, frame: np.ndarray, probability: float) -> list[SegmentMessage]:
        """Consume one frame and its probability. Returns the messages it causes, in order."""
        out: list[SegmentMessage] = []
        self.last_probability = probability
        boost = self._boost()
        is_speech = probability >= min(0.99, self.cfg.threshold + boost)
        is_silence = probability < min(0.98, self.cfg.silence_threshold + boost)
        index = self._frame_index
        self._frame_index += 1
        if self._detector is not None:
            self._recent.append((index, frame))

        if self._state == "idle":
            if is_speech:
                self._state = "pending"
                self._held = [frame]
                self._held_start_index = index
                self._speech_frames = 1
                self._silence_run = 0
                self._onset_index = index
                if self._min_speech_frames <= 1:
                    self._confirm_onset(out)
            elif self._pre_roll_frames:
                self._ring.append(frame)
            return out

        if self._state == "pending":
            self._held.append(frame)
            if is_speech:
                self._speech_frames += 1
                self._silence_run = 0
            elif is_silence or self._silence_run:
                self._silence_run += 1
            if self._speech_frames >= self._min_speech_frames:
                self._confirm_onset(out)
            elif self._silence_run >= self._end_frames:
                # Too short to be speech. Its frames become pre-roll for the next onset.
                for held in self._held:
                    if self._pre_roll_frames:
                        self._ring.append(held)
                self._held = []
                self._state = "idle"
            return out

        # speech
        self._segment_frames += 1
        if is_speech:
            if self._held:  # a pause ended: it belongs to the segment
                self._forward_held(out)
            self._reset_pause()
            self._emit_audio(out, [frame], index)
        elif is_silence or self._silence_run:
            if not self._held:
                self._held_start_index = index
            self._held.append(frame)
            self._silence_run += 1
            if self._silence_run == self._spec_frames and self._open_turn is None:
                self._candidate(out)
                if self._state != "speech":  # the detector said the turn is over
                    return out
            if self._silence_run >= self._end_target:
                self._close_pause(out, EndpointReason.SILENCE)
                return out
        else:  # between thresholds, not yet in a pause: still speech
            self._emit_audio(out, [frame], index)

        self._maybe_split(out, is_silence)
        return out

    def flush(self) -> list[SegmentMessage]:
        """End of stream: close an open segment, keep a pending one only if it is speech."""
        out: list[SegmentMessage] = []
        if self._state == "pending" and self._speech_frames >= self._min_speech_frames:
            self._confirm_onset(out)
        if self._state == "speech":
            pad = self._held[: self._pad_frames]
            if pad:
                self._emit_audio(
                    out, pad[self._pad_sent :], self._held_start_index + self._pad_sent
                )
                end_s = (self._held_start_index + len(pad)) * self.frame_s
            else:
                end_s = self._frame_index * self.frame_s
            self._end(out, end_s, EndpointReason.STOP)
        self._held = []
        self._state = "idle"
        self._ring.clear()
        return out

    # -- internals ------------------------------------------------------------------------

    def _next_seq(self) -> int:
        seq = self._seq
        self._seq += 1
        return seq

    def _confirm_onset(self, out: list[SegmentMessage], continuation: bool = False) -> None:
        pre = list(self._ring) if self._pre_roll_frames else []
        self._ring.clear()
        start_index = self._held_start_index - len(pre)
        self._segment_id += 1
        self._state = "speech"
        self._segment_start_index = start_index
        self._segment_frames = len(pre) + len(self._held)
        self._silence_run = 0
        if not continuation:
            self._turn_start_index = start_index
        self.onsets.append(self._onset_index * self.frame_s)
        out.append(
            SpeechStart(
                self.stream_id,
                self._next_seq(),
                self._segment_id,
                start_index * self.frame_s,
                self._clock(),
                continuation,
            )
        )
        self._emit_audio(out, pre + self._held, start_index)
        self._held = []

    def _emit_audio(self, out: list[SegmentMessage], frames: list[np.ndarray], index: int) -> None:
        if not frames:
            return
        samples = frames[0] if len(frames) == 1 else np.concatenate(frames)
        out.append(
            SpeechAudio(
                self.stream_id,
                self._next_seq(),
                self._segment_id,
                frozen_array(samples),
                self.sample_rate,
                index * self.frame_s,
                self._clock(),
            )
        )

    def _end(self, out: list[SegmentMessage], end_s: float, reason: EndpointReason) -> None:
        out.append(
            SpeechEnd(
                self.stream_id,
                self._next_seq(),
                self._segment_id,
                end_s,
                reason,
                self._clock(),
                self._open_turn,
                self._turn_probability,
            )
        )
        self._state = "idle"
        self._segment_frames = 0
        self._reset_pause()

    # -- pauses and speculative turns -----------------------------------------------------

    def _reset_pause(self) -> None:
        self._silence_run = 0
        self._pad_sent = 0
        self._end_target = self._end_frames
        self._open_turn = None
        self._turn_probability = None

    def _forward_held(self, out: list[SegmentMessage]) -> None:
        """Speech resumed (or a split): the held pause belongs to the segment. Forward what
        was not already forwarded as the pad of a candidate, after TurnResumed."""
        if self._open_turn is not None:
            out.append(
                TurnResumed(
                    self.stream_id,
                    self._next_seq(),
                    self._segment_id,
                    self._open_turn,
                    self._clock(),
                )
            )
            self._open_turn = None
            self._turn_probability = None
        self._emit_audio(out, self._held[self._pad_sent :], self._held_start_index + self._pad_sent)
        self._held = []
        self._pad_sent = 0

    def _close_pause(self, out: list[SegmentMessage], reason: EndpointReason) -> None:
        pad = self._held[: self._pad_frames]
        self._emit_audio(out, pad[self._pad_sent :], self._held_start_index + self._pad_sent)
        end_s = (self._held_start_index + len(pad)) * self.frame_s
        self._end(out, end_s, reason)
        # The silence after the pad is the pre-roll of whatever comes next.
        for held in self._held[self._pad_frames :]:
            if self._pre_roll_frames:
                self._ring.append(held)
        self._held = []

    def _turn_audio(self) -> np.ndarray:
        frames = [f for i, f in self._recent if i >= self._turn_start_index]
        return np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)

    def _candidate(self, out: list[SegmentMessage]) -> None:
        assert self.turn is not None
        pad = self._held[: self._pad_frames]
        self._emit_audio(out, pad, self._held_start_index)
        self._pad_sent = len(pad)
        self._turn_id += 1
        self._open_turn = self._turn_id
        probability = None
        if self._detector is not None:
            started = time.perf_counter()
            probability = float(self._detector(self._turn_audio()))
            self.last_turn_inference_s = time.perf_counter() - started
        self._turn_probability = probability
        out.append(
            TurnCandidate(
                self.stream_id,
                self._next_seq(),
                self._segment_id,
                self._turn_id,
                (self._held_start_index + len(pad)) * self.frame_s,
                probability,
                self._clock(),
            )
        )
        if probability is None:
            return
        if probability >= self.turn.complete_threshold:
            self._close_pause(out, EndpointReason.SILENCE)
        else:
            self._end_target = self._incomplete_frames

    def _maybe_split(self, out: list[SegmentMessage], is_silence: bool) -> None:
        if self._segment_frames < self._max_frames - self._search_frames:
            return
        if not (is_silence or self._segment_frames >= self._max_frames):
            return
        if self._open_turn is not None and self._segment_frames < self._max_frames:
            return  # this pause may end the turn: let it decide, unless the segment must go
        # Forward any held pause frames first: a split must not lose audio.
        if self._held:
            self._forward_held(out)
        self._end(out, self._frame_index * self.frame_s, EndpointReason.MAX_LENGTH)
        self._held_start_index = self._frame_index
        self._onset_index = self._frame_index
        self._confirm_onset(out, continuation=True)
