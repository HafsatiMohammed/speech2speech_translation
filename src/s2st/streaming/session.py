"""One streaming session: queues, workers, a source, a sink, and their lifecycle.

    source --AudioQueue--> VAD --SpeechFrameQueue--> ASR --TranscriptQueue-->
    translate --TranslationQueue--> TTS --PlaybackQueue--> playback -> device

Lifecycle: created -> running -> stopping -> stopped | cancelled | failed.

- `stop()`   graceful: the source stops, EOS(STOP) enters the AudioQueue and
             each worker flushes before forwarding it. Everything the user
             said is translated and played.
- `cancel()` abort: workers drop their backlog (counted, reported) and the
             playback buffer is cleared. A model call already running cannot
             be interrupted (the ports are synchronous); its result is dropped.
- A worker exception cancels the session and is reported once as an event.

Neither stop() nor cancel() blocks on inference: they enqueue and return.
`wait()` joins the threads; the GUI calls it from a helper thread.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

import numpy as np

from s2st.ports import ASR, TTS, Translator
from s2st.streaming.audio_io import AudioSink, AudioSource, PlaybackBuffer
from s2st.streaming.config import StreamingConfig
from s2st.streaming.messages import AudioChunk, EndOfStream, EOSReason, Stage, frozen_array
from s2st.streaming.queues import MonitoredQueue
from s2st.streaming.runtime import lock_for
from s2st.streaming.telemetry import EventBus, Telemetry
from s2st.streaming.turn import TurnDetector
from s2st.streaming.vad import VoiceActivityDetector
from s2st.streaming.workers import (
    ASRWorker,
    PlaybackWorker,
    SessionContext,
    TranslationWorker,
    TTSWorker,
    VADWorker,
    Worker,
)


class StreamingSession:
    def __init__(
        self,
        *,
        asr: ASR,
        translator: Translator,
        tts: TTS,
        vad: VoiceActivityDetector,
        turn_detector: TurnDetector | None = None,
        source: AudioSource,
        sink: AudioSink,
        cfg: StreamingConfig,
        source_language: str,
        target_language: str,
        bus: EventBus | None = None,
        realtime: bool = True,
        debug: bool = False,
        locks: dict[str, threading.Lock] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sample_interval_s: float = 0.1,
    ) -> None:
        self.stream_id = uuid.uuid4().hex[:8]
        self.cfg = cfg
        self.source = source
        self.sink = sink
        self.bus = bus or EventBus()
        self.telemetry = Telemetry(realtime=realtime, clock=clock)
        self._clock = clock
        self._sample_interval_s = sample_interval_s
        self.state = "created"
        self.error: BaseException | None = None
        self.failed_stage: Stage | None = None
        self._lock = threading.Lock()
        self._capture_seq = 0
        self._capture_samples = 0
        self._capture_closed = False
        self._done = threading.Event()

        q = {
            name: MonitoredQueue(name, clock)
            for name in ("audio", "speech", "transcript", "translation", "playback")
        }
        self.queues = q
        self.buffer = PlaybackBuffer(
            sink.sample_rate,
            cfg.playback.prebuffer_ms / 1000,
            cfg.playback.gap_ms / 1000,
            upstream_busy=self._upstream_busy,
            clock=clock,
        )
        self.ctx = SessionContext(
            stream_id=self.stream_id,
            cfg=cfg,
            source_language=source_language,
            target_language=target_language,
            bus=self.bus,
            telemetry=self.telemetry,
            clock=clock,
            on_failure=self._on_failure,
            playback_active=lambda: self.buffer.playing,
            playback_backlog_s=self._playback_backlog_s,
            turn_live=lambda turn_id: turn_id not in self.vad_worker.lost_turns,
            debug=debug,
        )
        locks = locks or {}
        self.vad_worker = VADWorker(self.ctx, q["audio"], q["speech"], vad, turn_detector)
        self.tts_worker = TTSWorker(
            self.ctx,
            q["translation"],
            q["playback"],
            tts,
            locks.get("tts") or lock_for(tts),
            sink.sample_rate,
        )
        self.workers: list[Worker] = [
            self.vad_worker,
            ASRWorker(
                self.ctx, q["speech"], q["transcript"], asr, locks.get("asr") or lock_for(asr)
            ),
            TranslationWorker(
                self.ctx,
                q["transcript"],
                q["translation"],
                translator,
                locks.get("translator") or lock_for(translator),
            ),
            self.tts_worker,
            PlaybackWorker(self.ctx, q["playback"], self.buffer),
        ]
        self._monitor = threading.Thread(
            target=self._monitor_loop, name=f"monitor-{self.stream_id}", daemon=True
        )

    # -- state ------------------------------------------------------------------------------

    def _set_state(self, state: str, **data: Any) -> None:
        self.state = state
        self.ctx.publish("state", Stage.CAPTURE, state=state, **data)

    @property
    def done(self) -> bool:
        return self._done.is_set()

    @property
    def vad_probability(self) -> float:
        return self.vad_worker.probability

    @property
    def input_level(self) -> float:
        return self.source.level

    def _playback_backlog_s(self) -> float:
        """Synthesized audio not yet played: in the device buffer plus in the PlaybackQueue."""
        queued = self.queues["playback"].stats().bytes / 4 / self.sink.sample_rate  # float32
        return self.buffer.buffered_s + queued

    def _upstream_busy(self) -> bool:
        """True while committed content is on its way to the playback buffer."""
        tts = self.tts_worker
        return bool(
            self.queues["translation"].qsize()
            or self.queues["playback"].qsize()
            or tts.pending
            or tts.synthesizing
        )

    # -- lifecycle --------------------------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self.state != "created":
                raise RuntimeError(
                    f"session {self.stream_id} cannot start from state {self.state!r}"
                )
            self._set_state("starting")
        self.sink.start(self.buffer)
        for w in self.workers:
            w.start()
        self._monitor.start()
        self.source.start(self._on_audio, self._on_source_end)
        self._set_state("running")

    def _on_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        """Runs on the source's thread (a microphone's audio callback): copy, enqueue, return."""
        if self._capture_closed:
            return
        chunk = AudioChunk(
            self.stream_id,
            self._capture_seq,
            frozen_array(samples),
            sample_rate,
            self._capture_samples / sample_rate,
            self._clock(),
        )
        self._capture_seq += 1
        self._capture_samples += len(samples)
        self.queues["audio"].put(chunk)

    def _on_source_end(self) -> None:
        self._close_capture(EOSReason.END_OF_INPUT)

    def _close_capture(self, reason: EOSReason) -> None:
        """Stop the source and send EOS exactly once."""
        with self._lock:
            if self._capture_closed:
                return
            self._capture_closed = True
        self.source.stop()
        self.queues["audio"].put(
            EndOfStream(self.stream_id, self._capture_seq, reason, self._clock())
        )

    def stop(self) -> None:
        """Graceful: finish translating and playing everything already said. Non-blocking."""
        if self.state in ("running", "starting"):
            self._set_state("stopping")
        threading.Thread(target=self._close_capture, args=(EOSReason.STOP,), daemon=True).start()

    def cancel(self) -> None:
        """Abort: drop in-flight work (reported, not silent). Non-blocking."""
        if self._done.is_set():
            return
        self.ctx.cancelled.set()
        self.buffer.clear()
        if self.state not in ("failed",):
            self._set_state("cancelling")
        threading.Thread(target=self._close_capture, args=(EOSReason.CANCEL,), daemon=True).start()

    def _on_failure(self, stage: Stage, exc: BaseException) -> None:
        with self._lock:
            if self.error is None:
                self.error, self.failed_stage = exc, stage
        self._set_state("failed", failed_stage=stage.value, message=f"{type(exc).__name__}: {exc}")
        self.ctx.cancelled.set()
        self.buffer.clear()
        threading.Thread(target=self._close_capture, args=(EOSReason.ERROR,), daemon=True).start()

    def wait(self, timeout: float | None = None) -> bool:
        """Join every worker (in pipeline order). True if all finished within `timeout`."""
        deadline = None if timeout is None else time.monotonic() + timeout
        for w in self.workers:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            w.join(remaining)
            if w.is_alive():
                return False
        self._finish()
        return True

    def _finish(self) -> None:
        with self._lock:
            if self._done.is_set():
                return
            self._done.set()
        self.sink.stop()
        self._monitor.join()
        self._sample()
        self.telemetry.finish()
        if self.error is not None:
            final = "failed"
        elif self.ctx.cancelled.is_set():
            final = "cancelled"
        else:
            final = "stopped"
        self._set_state(final)

    def run_until_done(self, timeout: float | None = None) -> bool:
        """For file sources: start, wait for the file to end and everything to play."""
        self.start()
        return self.wait(timeout)

    # -- monitoring -------------------------------------------------------------------------

    def _sample(self) -> None:
        stats = [q.stats() for q in self.queues.values()]
        self.telemetry.sample(stats, self.buffer.buffered_s)

    def _monitor_loop(self) -> None:
        ticks = 0
        while not self._done.wait(self._sample_interval_s):
            self._sample()
            ticks += 1
            if ticks % 2 == 0:  # 5 Hz for observers
                self.ctx.publish("metrics", Stage.CAPTURE, **self.telemetry.snapshot())
            if all(not w.is_alive() for w in self.workers):
                break
