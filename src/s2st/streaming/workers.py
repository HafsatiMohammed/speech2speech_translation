"""The five worker threads: VAD, ASR, translation, TTS, playback.

Each worker is one thread that owns one model (or device buffer), one input
queue, at most one output queue, and all the state its decisions need. Workers
share nothing mutable with each other; they communicate only through queues of
immutable messages, and report to observers through the session's event bus.

The common loop (`Worker.run`):

    get the next message (block; or wait until the stage's own deadline)
    check stream id and sequence number          -> a gap or a repeat is a bug: fail
    EndOfStream?  flush (STOP) or drop (CANCEL), forward it, exit
    cancelled?    drop the message, count it
    otherwise     handle it, maybe emit downstream

Shutdown is EOS propagation: the session puts one EndOfStream into the first
queue, and each worker forwards it after flushing its own state. A worker
exits only after it has forwarded EOS, so joining the last worker proves every
earlier one is done. An exception in any worker is reported once (the
session's fail handler cancels the whole session) and the worker forwards EOS(ERROR)
so the stages below it exit too.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from s2st.ports import ASR, TTS, ContextualTranslator, Translator
from s2st.streaming.audio_io import PlaybackBuffer, StreamResampler, apply_fades
from s2st.streaming.config import StreamingConfig
from s2st.streaming.frontend import AutomaticGain, time_stretch
from s2st.streaming.messages import (
    AudioChunk,
    EndOfStream,
    EndpointReason,
    EOSReason,
    Event,
    SpeculativeTranscript,
    SpeculativeTranslation,
    SpeechAudio,
    SpeechEnd,
    SpeechStart,
    Stage,
    SynthesizedAudio,
    TranscriptCommit,
    TranslationCommit,
    TurnCandidate,
    TurnResumed,
    frozen_array,
)
from s2st.streaming.policies.asr import (
    AdaptiveIntervalPolicy,
    ASRState,
    make_commitment_policy,
)
from s2st.streaming.policies.translation import MTState, make_translation_policy, remove_overlap
from s2st.streaming.policies.tts import PhrasePolicy, TTSState
from s2st.streaming.queues import MonitoredQueue
from s2st.streaming.recognizer import StreamingRecognizer
from s2st.streaming.telemetry import EventBus, Telemetry
from s2st.streaming.text import is_unspaced, join_units, split_units
from s2st.streaming.turn import TurnDetector
from s2st.streaming.vad import Segmenter, VoiceActivityDetector


class SpeculationCache:
    """Results computed ahead of time, keyed by the exact input of the model call.

    The commit path asks it before calling a model. A hit is, by construction,
    what that call would have returned for that input, so speculation can only
    change *when* a result is ready, never *what* is committed. The oldest
    entries are evicted: a lost turn simply leaves its entries to age out.
    """

    def __init__(self, capacity: int = 16) -> None:
        self.capacity = capacity
        self._items: dict[Any, Any] = {}

    def put(self, key: Any, value: Any) -> None:
        self._items.pop(key, None)
        self._items[key] = value
        while len(self._items) > self.capacity:
            self._items.pop(next(iter(self._items)))

    def __contains__(self, key: Any) -> bool:
        return key in self._items

    def get(self, key: Any) -> Any | None:
        return self._items.get(key)

    def __len__(self) -> int:
        return len(self._items)


class ProtocolError(RuntimeError):
    """A message arrived out of order, twice, or from another stream. Always a bug."""


@dataclass
class SessionContext:
    """What every worker of one session shares. Only thread-safe objects in here."""

    stream_id: str
    cfg: StreamingConfig
    source_language: str
    target_language: str
    bus: EventBus
    telemetry: Telemetry
    clock: Callable[[], float] = time.monotonic
    cancelled: threading.Event = field(default_factory=threading.Event)
    on_failure: Callable[[Stage, BaseException], None] = lambda stage, exc: None
    playback_active: Callable[[], bool] = lambda: False
    playback_backlog_s: Callable[[], float] = lambda: 0.0
    turn_live: Callable[[int], bool] = lambda turn_id: True
    """False once the VAD knows the speculative turn `turn_id` was lost (speech resumed).
    Stages check it before spending a model call on that turn."""
    debug: bool = False

    def publish(self, kind: str, stage: Stage, **data: Any) -> None:
        self.bus.publish(Event(kind, self.stream_id, stage, self.clock(), data))


class Worker(threading.Thread):
    stage: Stage

    def __init__(
        self, ctx: SessionContext, inbox: MonitoredQueue, outbox: MonitoredQueue | None
    ) -> None:
        super().__init__(name=f"{self.stage.value}-{ctx.stream_id}", daemon=True)
        self.ctx = ctx
        self.inbox = inbox
        self.outbox = outbox
        self._expected_seq = 0
        self._out_seq = 0
        self.discarded = 0
        self.failed: BaseException | None = None

    # -- helpers for subclasses -----------------------------------------------------------

    def next_seq(self) -> int:
        seq = self._out_seq
        self._out_seq += 1
        return seq

    def emit(self, message: Any) -> None:
        assert self.outbox is not None
        self.outbox.put(message)

    @contextmanager
    def busy(self, what: str):
        """Mark the stage active (GUI) around a model call and time it."""
        self.ctx.publish("activity", self.stage, active=True, what=what)
        try:
            yield
        finally:
            self.ctx.publish("activity", self.stage, active=False, what=what)

    def decision(self, action: str, reason: str, **details: Any) -> None:
        self.ctx.publish("decision", self.stage, action=action, reason=reason, **details)

    # -- hooks ----------------------------------------------------------------------------

    def handle(self, message: Any) -> None:
        raise NotImplementedError

    def flush(self) -> None:
        """EOS(STOP): emit everything still held."""

    def abort(self) -> None:
        """EOS(CANCEL / ERROR): drop held state, report what was dropped."""

    def timeout_s(self) -> float | None:
        """How long to wait for input before `on_timeout` (None: block)."""
        return None

    def on_timeout(self) -> None:
        pass

    def finished(self) -> None:
        """Last call on the worker thread, success or not."""

    # -- loop -----------------------------------------------------------------------------

    def _check(self, message: Any) -> None:
        if message.stream_id != self.ctx.stream_id:
            raise ProtocolError(
                f"{self.stage.value}: message from stream {message.stream_id!r} "
                f"in {self.ctx.stream_id!r}"
            )
        if message.seq != self._expected_seq:
            raise ProtocolError(
                f"{self.stage.value}: expected seq {self._expected_seq}, got {message.seq} "
                f"({type(message).__name__}): a message was lost or duplicated"
            )
        self._expected_seq += 1

    def _forward_eos(self, reason: EOSReason) -> None:
        if self.outbox is not None:
            self.emit(EndOfStream(self.ctx.stream_id, self.next_seq(), reason, self.ctx.clock()))

    def run(self) -> None:
        wait_name = f"queue_wait_{self.inbox.name}_s"
        try:
            while True:
                try:
                    message, waited = self.inbox.get_with_wait(self.timeout_s())
                except queue.Empty:
                    if not self.ctx.cancelled.is_set():
                        self.on_timeout()
                    continue
                self._check(message)
                if isinstance(message, EndOfStream):
                    if message.flush and not self.ctx.cancelled.is_set():
                        self.flush()
                    else:
                        self.abort()
                    self._forward_eos(message.reason)
                    return
                if self.ctx.cancelled.is_set():
                    self.discarded += 1
                    continue
                self.ctx.telemetry.observe(wait_name, waited)
                self.handle(message)
        except BaseException as exc:  # noqa: BLE001 - reported, then the session is cancelled
            self.failed = exc
            try:
                self.ctx.publish(
                    "error",
                    self.stage,
                    message=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                )
                self.ctx.on_failure(self.stage, exc)
            finally:
                # Whatever happens above, the stages below must learn that the stream ended.
                self._forward_eos(EOSReason.ERROR)
        finally:
            if self.discarded:
                self.ctx.publish(
                    "decision",
                    self.stage,
                    action="discarded",
                    reason="cancelled",
                    count=self.discarded,
                )
            self.finished()


# --- VAD ------------------------------------------------------------------------------------


class VADWorker(Worker):
    """AudioChunk (any rate) -> resample to 16 kHz -> 512-sample frames -> Silero -> segments."""

    stage = Stage.VAD

    def __init__(
        self, ctx, inbox, outbox, vad: VoiceActivityDetector, turn: TurnDetector | None = None
    ) -> None:
        super().__init__(ctx, inbox, outbox)
        self.vad = vad
        self.vad.reset()  # recurrent state must never leak between sessions
        boost = ctx.cfg.vad.echo_threshold_boost
        self.segmenter = Segmenter(
            ctx.cfg.vad,
            ctx.stream_id,
            frame_size=vad.frame_size,
            sample_rate=vad.sample_rate,
            clock=ctx.clock,
            threshold_boost=(lambda: boost if ctx.playback_active() else 0.0)
            if boost
            else (lambda: 0.0),
            turn=ctx.cfg.turn,
            turn_detector=turn,
        )
        self.open_turn: int | None = None  # read by other workers through ctx.turn_live
        self.lost_turns: set[int] = set()
        self._resampler: StreamResampler | None = None
        vcfg = ctx.cfg.vad
        self.agc = (
            AutomaticGain(vad.sample_rate, vcfg.agc_target_dbfs, vcfg.agc_max_gain_db)
            if vcfg.agc
            else None
        )
        self._pending = np.zeros(0, dtype=np.float32)
        self.probability = 0.0  # latest, read by the GUI meter (a float store is atomic)

    def handle(self, chunk: AudioChunk) -> None:
        tel = self.ctx.telemetry
        if self._resampler is None:
            self._resampler = StreamResampler(chunk.sample_rate, self.vad.sample_rate)
            # Audio time 0 was captured one chunk duration before this chunk was stamped.
            tel.set_anchor(chunk.created_s - chunk.duration_s - chunk.audio_start_s)
        elif chunk.sample_rate != self._resampler.in_rate:
            raise ValueError(f"capture rate changed mid-stream: {chunk.sample_rate}")
        tel.count("audio_in_s", chunk.duration_s)
        self._consume(self._resampler.process(chunk.samples))

    def _consume(self, samples: np.ndarray) -> None:
        if len(samples):
            self._pending = (
                np.concatenate([self._pending, samples]) if len(self._pending) else samples
            )
        n = self.vad.frame_size
        while len(self._pending) >= n:
            frame, self._pending = self._pending[:n], self._pending[n:]
            if self.agc is not None:
                frame = self.agc.process(frame)
            p = self.vad(frame)
            self.probability = p
            self._route(self.segmenter.push(frame, p))

    def _route(self, messages) -> None:
        tel = self.ctx.telemetry
        for m in messages:
            # The segmenter numbers its own messages; EOS continues the same sequence.
            self._out_seq = m.seq + 1
            self.emit(m)
            if isinstance(m, SpeechStart):
                onset = self.segmenter.onsets[-1]
                wall = tel.wall_of_audio(onset)
                if wall is not None:
                    tel.observe("vad_onset_detection_s", m.created_s - wall)
                tel.mark("first_speech_onset_audio_wall", wall if wall is not None else m.created_s)
                tel.count("speech_segments")
                self.ctx.publish(
                    "speech_start",
                    self.stage,
                    segment_id=m.segment_id,
                    audio_s=onset,
                    continuation=m.continuation,
                )
            elif isinstance(m, SpeechEnd):
                if m.turn_id is not None:
                    self.open_turn = None
                    tel.count("turn_confirmed")
                    early = m.turn_probability is not None and m.turn_probability >= (
                        self.ctx.cfg.turn.complete_threshold
                    )
                    if early:
                        tel.count("turn_confirmed_by_detector")
                    self.ctx.publish(
                        "turn",
                        self.stage,
                        action="confirmed",
                        turn_id=m.turn_id,
                        segment_id=m.segment_id,
                        by="detector" if early else m.reason.value,
                    )
                self.ctx.publish(
                    "speech_end",
                    self.stage,
                    segment_id=m.segment_id,
                    audio_s=m.audio_end_s,
                    reason=m.reason.value,
                )
            elif isinstance(m, TurnCandidate):
                self.open_turn = m.turn_id
                tel.count("turn_candidates")
                if m.probability is not None:
                    tel.observe("smart_turn_inference_s", self.segmenter.last_turn_inference_s)
                    tel.observe("smart_turn_probability", m.probability)
                    if m.probability < self.ctx.cfg.turn.complete_threshold:
                        tel.count("turn_extended")
                self.ctx.publish(
                    "turn",
                    self.stage,
                    action="candidate",
                    turn_id=m.turn_id,
                    segment_id=m.segment_id,
                    audio_s=m.audio_end_s,
                    probability=m.probability,
                )
            elif isinstance(m, TurnResumed):
                self.lost_turns.add(m.turn_id)
                self.open_turn = None
                tel.count("turn_resumed")
                self.ctx.publish(
                    "turn", self.stage, action="resumed", turn_id=m.turn_id, segment_id=m.segment_id
                )

    def flush(self) -> None:
        if self._resampler is not None:
            self._consume(self._resampler.flush())
        if len(self._pending):  # last partial frame: pad with silence so no speech is lost
            pad = np.zeros(self.vad.frame_size - len(self._pending), dtype=np.float32)
            frame = np.concatenate([self._pending, pad])
            if self.agc is not None:
                frame = self.agc.process(frame)
            self._pending = np.zeros(0, dtype=np.float32)
            self._route(self.segmenter.push(frame, self.vad(frame)))
        self._route(self.segmenter.flush())

    def abort(self) -> None:
        pass  # an open segment is simply not closed: downstream drops it too

    def _forward_eos(self, reason: EOSReason) -> None:
        self._out_seq = max(self._out_seq, self.segmenter._seq)
        super()._forward_eos(reason)


# --- ASR ------------------------------------------------------------------------------------


class ASRWorker(Worker):
    """Speech segments -> rolling-window ASR -> committed source words (+ partials to the GUI)."""

    stage = Stage.ASR

    def __init__(self, ctx, inbox, outbox, asr: ASR, lock: threading.Lock) -> None:
        super().__init__(ctx, inbox, outbox)
        cfg = ctx.cfg.asr
        self.lock = lock
        self.inference = AdaptiveIntervalPolicy(cfg)
        self.recognizer = StreamingRecognizer(
            asr, cfg, make_commitment_policy(cfg), ctx.source_language, clock=ctx.clock
        )
        self.in_speech = False
        self.segment_id = -1
        self.last_run_at: float | None = None
        self.last_cost = 0.0

    def _state(self) -> ASRState:
        return ASRState(
            now_s=self.ctx.clock(),
            last_inference_at_s=self.last_run_at,
            last_inference_cost_s=self.last_cost,
            new_audio_s=self.recognizer.new_audio_s,
            buffer_s=self.recognizer.buffer_s,
            backlog=self.inbox.qsize(),
            in_speech=self.in_speech,
        )

    def handle(self, message) -> None:
        if isinstance(message, SpeechStart):
            self.in_speech = True
            self.segment_id = message.segment_id
            self.recognizer.start_segment(message.audio_start_s, message.continuation)
            self.last_run_at = None
        elif isinstance(message, SpeechAudio):
            if message.segment_id != self.segment_id or not self.in_speech:
                raise ProtocolError(f"asr: audio for segment {message.segment_id} outside it")
            self.recognizer.append(message.samples, message.audio_start_s)
            self._maybe_infer()
        elif isinstance(message, SpeechEnd):
            self._finalize(message.reason)
            self.in_speech = False
        elif isinstance(message, TurnCandidate):
            if message.segment_id != self.segment_id or not self.in_speech:
                raise ProtocolError(f"asr: turn candidate outside segment {message.segment_id}")
            self._speculate(message)
        elif isinstance(message, TurnResumed):
            pass  # the resumed audio follows; the speculative decode is simply superseded
        else:
            raise ProtocolError(f"asr: unexpected {type(message).__name__}")

    def _speculate(self, candidate: TurnCandidate) -> None:
        """Decode the whole segment now, as its finalize would, and pass the words on."""
        tel = self.ctx.telemetry
        # Whatever is queued behind the candidate is either its SpeechEnd (finalize does the
        # same work at once) or resumed speech (the turn is lost): both make this moot.
        if self.inbox.qsize() > 0 or not self.ctx.turn_live(candidate.turn_id):
            tel.count("asr_speculation_skipped")
            return
        with self.busy("speculate"), self.lock:
            step = self.recognizer.speculate()
        if step.ran_inference:
            tel.observe("asr_inference_s", step.inference_s)
            tel.count("asr_runs")
            self.last_run_at = self.ctx.clock()
            self.last_cost = step.inference_s
        tel.count("asr_speculations")
        words = step.decision.commit
        text = join_units([w.text for w in words], self.ctx.source_language)
        self.emit(
            SpeculativeTranscript(
                self.ctx.stream_id,
                self.next_seq(),
                self.segment_id,
                candidate.turn_id,
                words,
                text,
                self.ctx.clock(),
            )
        )
        if self.ctx.debug:
            self.decision("speculate", "turn candidate", turn_id=candidate.turn_id, words=text)

    def timeout_s(self) -> float | None:
        # In a pause the VAD holds frames back; run on what we have once the interval is due.
        if not self.in_speech or self.last_run_at is None or self.recognizer.new_audio_s <= 0:
            return None
        interval = self.inference.interval(self.last_cost)
        return max(0.0, self.last_run_at + interval - self.ctx.clock())

    def on_timeout(self) -> None:
        self._maybe_infer()

    def _maybe_infer(self) -> None:
        decision = self.inference.should_infer(self._state())
        if not decision.run:
            return
        with self.busy("recognize"), self.lock:
            step = self.recognizer.step()
        self.last_run_at = self.ctx.clock()
        self.last_cost = step.inference_s
        tel = self.ctx.telemetry
        tel.observe("asr_inference_s", step.inference_s)
        tel.observe("asr_interval_s", decision.interval_s)
        tel.observe("asr_buffer_s", step.buffer_s)
        tel.count("asr_runs")
        if step.buffer_s:
            tel.observe("asr_window_rtf", step.inference_s / step.buffer_s)
        self._publish(step.decision, None)

    def _finalize(self, reason: EndpointReason) -> None:
        with self.busy("finalize"), self.lock:
            step = self.recognizer.finalize(reason)
        if step.ran_inference:
            self.ctx.telemetry.observe("asr_inference_s", step.inference_s)
            self.ctx.telemetry.count("asr_runs")
        self._publish(step.decision, reason)

    def _publish(self, decision, endpoint: EndpointReason | None) -> None:
        tel = self.ctx.telemetry
        lang = self.ctx.source_language
        now = self.ctx.clock()
        pending_text = join_units([w.text for w in decision.pending], lang)
        if decision.commit or decision.pending:
            tel.mark("first_partial_transcript", now)
        self.ctx.publish(
            "partial_transcript", self.stage, segment_id=self.segment_id, provisional=pending_text
        )
        if self.ctx.debug or decision.commit:
            self.decision(
                "commit" if decision.commit else "wait",
                decision.reason,
                committed=[w.text for w in decision.commit],
                pending=[w.text for w in decision.pending],
                **decision.details,
            )
        if not decision.commit and endpoint is None:
            return
        text = join_units([w.text for w in decision.commit], lang)
        msg = TranscriptCommit(
            self.ctx.stream_id,
            self.next_seq(),
            self.segment_id,
            decision.commit,
            text,
            endpoint,
            decision.reason,
            now,
        )
        self.emit(msg)
        if decision.commit:
            tel.mark("first_committed_transcript", now)
            tel.count("asr_committed_words", len(decision.commit))
            for w in decision.commit:
                wall = tel.wall_of_audio(w.end_s)
                if wall is not None:
                    tel.observe("asr_commit_lag_s", now - wall)
        self.ctx.publish(
            "transcript_commit",
            self.stage,
            segment_id=self.segment_id,
            text=text,
            reason=decision.reason,
            endpoint=endpoint.value if endpoint else None,
        )

    def flush(self) -> None:
        if self.in_speech:  # the VAD always closes its segment first; this is a safety net
            self._finalize(EndpointReason.STOP)
            self.in_speech = False


# --- Translation ----------------------------------------------------------------------------


@dataclass
class _PendingUnit:
    text: str
    audio_start_s: float
    audio_end_s: float
    segment_id: int
    arrived_s: float


def continuation_case(previous_target: str, source: str, target: str, language: str) -> str:
    """Lower-case the first letter of a segment that continues an unfinished sentence.

    A batch translator capitalizes every input as if it were a sentence. When the
    previous committed target did not end a sentence and the source segment does
    not start with a capital, the capital is an artefact of segmentation.
    """
    from s2st.streaming.text import ends_sentence

    if is_unspaced(language) or not previous_target or ends_sentence(previous_target.split()[-1]):
        return target
    first_src = source.lstrip()[:1]
    if not first_src or not first_src.islower():
        return target
    first_word = target.split()[0]
    if len(first_word) > 1 and first_word[0].isupper() and not first_word[1:2].isupper():
        return target[0].lower() + target[1:]
    return target


class TranslationWorker(Worker):
    """Committed source words -> retranslation of pending text -> committed target segments."""

    stage = Stage.TRANSLATE

    def __init__(self, ctx, inbox, outbox, translator: Translator, lock: threading.Lock) -> None:
        super().__init__(ctx, inbox, outbox)
        self.translator = translator
        self.lock = lock
        self.cfg = ctx.cfg.mt
        self.policy = make_translation_policy(self.cfg)
        self.pending: list[_PendingUnit] = []
        self.utterance_end = False
        self.history: list[tuple[str, str]] = []  # committed (source, target), in order
        self.translations: list[str] = []  # provisional translations of the current pending text
        self._translated_pending: tuple[str, ...] | None = None
        self.contextual = (
            isinstance(translator, ContextualTranslator) and self.cfg.context_segments > 0
        )
        self.cache = SpeculationCache()

    def handle(self, msg: TranscriptCommit | SpeculativeTranscript) -> None:
        if isinstance(msg, SpeculativeTranscript):
            self._speculate(msg)
            return
        now = self.ctx.clock()
        for w in msg.words:
            self.pending.append(_PendingUnit(w.text, w.start_s, w.end_s, msg.segment_id, now))
        if msg.words:
            self.utterance_end = False
        if msg.endpoint in (EndpointReason.SILENCE, EndpointReason.STOP):
            self.utterance_end = True
        self._advance(end_of_stream=False)

    def timeout_s(self) -> float | None:
        if not self.pending:
            return None
        age = self.ctx.clock() - self.pending[0].arrived_s
        targets = [self.cfg.max_wait_ms / 1000, self.cfg.hard_max_wait_ms / 1000]
        due = [t - age for t in targets if t > age]
        # Past max_wait but unstable: re-check once a new provisional translation could exist.
        return min(due) if due else 0.25

    def on_timeout(self) -> None:
        self._advance(end_of_stream=False)

    def flush(self) -> None:
        self._advance(end_of_stream=True)

    def abort(self) -> None:
        if self.pending:
            self.decision("discarded", "cancelled", units=len(self.pending))
        self.pending = []

    def _state(self, end_of_stream: bool) -> MTState:
        age = self.ctx.clock() - self.pending[0].arrived_s if self.pending else 0.0
        return MTState(
            pending=tuple(u.text for u in self.pending),
            oldest_age_s=age,
            utterance_end=self.utterance_end,
            end_of_stream=end_of_stream,
            translations=tuple(self.translations),
        )

    def _context(self, history: list[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
        """What a contextual translator is given besides the text: part of the cache key."""
        return tuple(history[-self.cfg.context_segments :]) if self.contextual else ()

    _METRIC = {
        "translate": "mt_inference_s",
        "retranslate": "mt_provisional_s",
        "speculate": "mt_speculative_s",
    }

    def _translate(self, text: str, what: str, context: tuple = ()) -> str:
        if what == "translate":
            cached = self.cache.get((text, context))
            if cached is not None:
                self.ctx.telemetry.count("mt_speculation_hits")
                return cached
        src, tgt = self.ctx.source_language, self.ctx.target_language
        with self.busy(what), self.lock:
            started = self.ctx.clock()
            if self.contextual:
                result = self.translator.translate_in_context(text, src, tgt, list(context))
            else:
                result = self.translator.translate(text, src, tgt)
            cost = self.ctx.clock() - started
        self.ctx.telemetry.observe(self._METRIC[what], cost)
        return result.text.strip()

    def _finish(self, history: list[tuple[str, str]], source: str, target: str) -> tuple[str, int]:
        """Committed-text hygiene against the previous commit: (target, repeated words removed)."""
        removed = 0
        if history and target:
            target, removed = remove_overlap(history[-1][1], target)
        if history and target:
            target = continuation_case(history[-1][1], source, target, self.ctx.target_language)
        return target, removed

    def _speculate(self, msg: SpeculativeTranscript) -> None:
        """Translate, ahead of time, what the end of this turn would commit, exactly as
        `_commit` will (same units, same context), so the commit path finds it cached."""
        tel = self.ctx.telemetry
        if self.inbox.qsize() > 0 or not self.ctx.turn_live(msg.turn_id):
            tel.count("mt_speculation_skipped")
            return
        now = self.ctx.clock()
        pending = list(self.pending) + [
            _PendingUnit(w.text, w.start_s, w.end_s, msg.segment_id, now) for w in msg.words
        ]
        history = list(self.history)
        commits: list[TranslationCommit] = []
        while pending:
            age = now - pending[0].arrived_s
            decision = self.policy.decide(
                MTState(tuple(u.text for u in pending), age, True, False, ())
            )
            if not decision.commit:
                break
            units, pending = pending[: decision.commit], pending[decision.commit :]
            source = join_units([u.text for u in units], self.ctx.source_language)
            context = self._context(history)
            raw = self.cache.get((source, context))
            if raw is None:
                if not self.ctx.turn_live(msg.turn_id):
                    tel.count("mt_speculation_abandoned")
                    return
                raw = self._translate(source, "speculate", context)
                self.cache.put((source, context), raw)
                tel.count("mt_speculations")
            target, _ = self._finish(history, source, raw)
            history.append((source, target))
            del history[: -max(self.cfg.context_segments, 1)]
            commits.append(
                TranslationCommit(
                    self.ctx.stream_id,
                    -1,
                    units[-1].segment_id,
                    source,
                    target,
                    units[0].audio_start_s,
                    units[-1].audio_end_s,
                    decision.reason,
                    not pending,
                    now,
                )
            )
        if not commits:
            return
        self.emit(
            SpeculativeTranslation(
                self.ctx.stream_id, self.next_seq(), msg.turn_id, tuple(commits), self.ctx.clock()
            )
        )
        self.ctx.publish(
            "partial_translation",
            self.stage,
            provisional=" ".join(c.text for c in commits if c.text),
            speculative=True,
        )

    def _advance(self, end_of_stream: bool) -> None:
        while self.pending:
            decision = self.policy.decide(self._state(end_of_stream))
            if self.ctx.debug or decision.commit:
                self.decision(
                    "commit" if decision.commit else "wait",
                    decision.reason,
                    units=decision.commit,
                    pending=len(self.pending),
                    **decision.details,
                )
            if not decision.commit:
                break
            self._commit(decision.commit, decision.reason, end_of_stream)
        if not self.pending:
            self.utterance_end = False
        self._provisional()

    def _commit(self, n: int, reason: str, end_of_stream: bool) -> None:
        units, self.pending = self.pending[:n], self.pending[n:]
        src_lang = self.ctx.source_language
        source = join_units([u.text for u in units], src_lang)
        target = self._translate(source, "translate", self._context(self.history))
        target, removed = self._finish(self.history, source, target)
        if removed:
            self.decision(
                "conflict",
                "translation repeated committed text; repeat removed",
                removed_words=removed,
            )
        if source.strip() and not target:
            self.decision("warning", "empty translation for non-empty source", source=source)
        self.history.append((source, target))
        del self.history[: -max(self.cfg.context_segments, 1)]
        self.translations = []
        self._translated_pending = None
        now = self.ctx.clock()
        tel = self.ctx.telemetry
        tel.observe("mt_commit_wait_s", now - units[0].arrived_s)
        tel.mark("first_translation", now)
        tel.count("mt_commits")
        last_segment_flush = self.utterance_end and not self.pending
        msg = TranslationCommit(
            self.ctx.stream_id,
            self.next_seq(),
            units[-1].segment_id,
            source,
            target,
            units[0].audio_start_s,
            units[-1].audio_end_s,
            reason,
            last_segment_flush or end_of_stream,
            now,
        )
        self.emit(msg)
        self.ctx.publish(
            "translation_commit",
            self.stage,
            segment_id=msg.segment_id,
            source=source,
            text=target,
            reason=reason,
            utterance_end=msg.utterance_end,
        )
        self.ctx.publish("partial_translation", self.stage, provisional="")

    def _provisional(self) -> None:
        """Retranslate the pending text for display, unless newer input is already queued."""
        if not self.cfg.retranslate or not self.pending:
            if not self.pending:
                self.ctx.publish("partial_translation", self.stage, provisional="")
            return
        units = tuple(u.text for u in self.pending)
        if units == self._translated_pending:
            return
        if self.inbox.qsize() > 0:  # coalesce: a newer commit will make this one obsolete
            self.ctx.telemetry.count("mt_provisional_skipped")
            return
        text = self._translate(join_units(list(units), self.ctx.source_language), "retranslate")
        self._translated_pending = units
        self.translations.append(text)
        del self.translations[:-4]
        self.ctx.publish("partial_translation", self.stage, provisional=text)


# --- TTS ------------------------------------------------------------------------------------


@dataclass
class _TargetUnit:
    text: str
    source_audio_start_s: float | None
    source_audio_end_s: float | None
    segment_id: int
    arrived_s: float
    commit_end: bool = False


class TTSWorker(Worker):
    """Committed target text -> phrases -> synthesized audio at the output device rate."""

    stage = Stage.TTS

    def __init__(
        self, ctx, inbox, outbox, tts: TTS, lock: threading.Lock, output_rate: int
    ) -> None:
        super().__init__(ctx, inbox, outbox)
        self.tts = tts
        self.lock = lock
        self.output_rate = output_rate
        self.cfg = ctx.cfg.tts
        lang = ctx.target_language
        self.policy = PhrasePolicy(self.cfg, unit_scale=3 if is_unspaced(lang) else 1)
        self.pending: list[_TargetUnit] = []
        self.utterance_end = False
        self.synthesizing = False  # read by the playback buffer's underrun check
        self.cache = SpeculationCache()

    def _units(self, msg: TranslationCommit, now: float) -> list[_TargetUnit]:
        units = split_units(msg.text, self.ctx.target_language)
        return [
            _TargetUnit(
                unit,
                msg.source_audio_start_s,
                msg.source_audio_end_s,
                msg.segment_id,
                now,
                i == len(units) - 1,
            )
            for i, unit in enumerate(units)
        ]

    def handle(self, msg: TranslationCommit | SpeculativeTranslation) -> None:
        if isinstance(msg, SpeculativeTranslation):
            self._speculate(msg)
            return
        self.pending.extend(self._units(msg, self.ctx.clock()))
        self.utterance_end = msg.utterance_end
        self._advance(end_of_stream=False)

    def _phrases(
        self, pending: list[_TargetUnit], utterance_end: bool, end_of_stream: bool
    ) -> tuple[list[tuple[list[_TargetUnit], str]], list[_TargetUnit]]:
        """Cut `pending` into phrases with the phrase policy: ([(units, reason)], rest)."""
        out = []
        while pending:
            age = self.ctx.clock() - pending[0].arrived_s
            decision = self.policy.decide(
                TTSState(
                    tuple(u.text for u in pending),
                    age,
                    utterance_end,
                    end_of_stream,
                    tuple(u.commit_end for u in pending),
                )
            )
            if not decision.synthesize:
                break
            out.append((pending[: decision.synthesize], decision.reason))
            pending = pending[decision.synthesize :]
        return out, pending

    def _speculate(self, msg: SpeculativeTranslation) -> None:
        """Synthesize, ahead of time, the phrases these commits would produce, replaying
        `handle` commit by commit so the phrasing matches; keep the audio, emit nothing."""
        tel = self.ctx.telemetry
        if not self.ctx.cfg.turn.speculate_tts or not msg.commits:
            return
        if self.inbox.qsize() > 0 or not self.ctx.turn_live(msg.turn_id):
            tel.count("tts_speculation_skipped")
            return
        now = self.ctx.clock()
        pending = list(self.pending)
        texts = []
        for commit in msg.commits:
            pending.extend(self._units(commit, now))
            phrases, pending = self._phrases(pending, commit.utterance_end, False)
            texts += [join_units([u.text for u in p], self.ctx.target_language) for p, _ in phrases]
        for text in texts:
            if text in self.cache:
                continue
            if not self.ctx.turn_live(msg.turn_id):
                tel.count("tts_speculation_abandoned")
                return
            with self.busy("speculate"), self.lock:
                started = self.ctx.clock()
                audio = self.tts.synthesize(text, self.ctx.target_language)
                cost = self.ctx.clock() - started
            tel.observe("tts_speculative_s", cost)
            tel.count("tts_speculations")
            self.cache.put(text, audio)

    def timeout_s(self) -> float | None:
        if not self.pending:
            return None
        age = self.ctx.clock() - self.pending[0].arrived_s
        return max(0.0, self.cfg.max_wait_ms / 1000 - age)

    def on_timeout(self) -> None:
        self._advance(end_of_stream=False)

    def flush(self) -> None:
        self._advance(end_of_stream=True)

    def abort(self) -> None:
        if self.pending:
            self.decision("discarded", "cancelled", units=len(self.pending))
        self.pending = []

    def _advance(self, end_of_stream: bool) -> None:
        phrases, self.pending = self._phrases(self.pending, self.utterance_end, end_of_stream)
        for units, reason in phrases:
            self._synthesize(units, reason, last=(units is phrases[-1][0]) and not self.pending)
        if not self.pending:
            self.utterance_end = False

    def catch_up_rate(self) -> float:
        """Playback tempo for the next phrase: 1.0 until the backlog passes speedup_after_s,
        then linear up to max_speedup at speedup_full_s. Bounded lag needs the output to be
        able to go faster than the input; a translation is often longer than its source."""
        cfg = self.cfg
        if cfg.max_speedup <= 1.0:
            return 1.0
        backlog = self.ctx.playback_backlog_s()
        span = max(1e-6, cfg.speedup_full_s - cfg.speedup_after_s)
        frac = min(1.0, max(0.0, (backlog - cfg.speedup_after_s) / span))
        return 1.0 + frac * (cfg.max_speedup - 1.0)

    def _synthesize(self, units: list[_TargetUnit], reason: str, last: bool = False) -> None:
        text = join_units([u.text for u in units], self.ctx.target_language)
        tel = self.ctx.telemetry
        audio = self.cache.get(text)
        hit = audio is not None
        cost = 0.0
        if hit:
            tel.count("tts_speculation_hits")
        else:
            self.synthesizing = True
            try:
                with self.busy("synthesize"), self.lock:
                    started = self.ctx.clock()
                    audio = self.tts.synthesize(text, self.ctx.target_language)
                    cost = self.ctx.clock() - started
            finally:
                self.synthesizing = False
            tel.observe("tts_inference_s", cost)
        if audio.sample_rate != self.output_rate:
            from s2st.audio import resample

            audio = resample(audio, self.output_rate)
        samples = audio.samples
        rate = self.catch_up_rate()
        if rate > 1.0:
            samples = time_stretch(samples, rate, audio.sample_rate)
            tel.observe("tts_speedup", rate)
        samples = apply_fades(samples, audio.sample_rate, self.cfg.fade_ms)
        peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
        if peak > 1.0:  # never clip: scale the phrase down instead
            samples = samples / peak
        tel.count("tts_audio_out_s", len(samples) / self.output_rate)
        tel.count("tts_phrases")
        if not len(samples):
            self.decision("warning", "TTS produced no audio", text=text)
            return
        now = self.ctx.clock()
        tel.mark("first_synthesized_audio", now)
        msg = SynthesizedAudio(
            self.ctx.stream_id,
            self.next_seq(),
            units[-1].segment_id,
            text,
            frozen_array(samples),
            self.output_rate,
            units[0].source_audio_start_s,
            units[-1].source_audio_end_s,
            now,
            utterance_end=last and self.utterance_end,
            speculative_hit=hit,
        )
        self.emit(msg)
        self.decision(
            "synthesize",
            reason,
            speculative=hit,
            text=text,
            seconds=round(msg.duration_s, 3),
            inference_s=round(cost, 3),
            speedup=round(rate, 3),
        )


# --- Playback -------------------------------------------------------------------------------


class PlaybackWorker(Worker):
    """Synthesized audio -> the device's playback buffer, in order; reports what actually played."""

    stage = Stage.PLAYBACK

    def __init__(self, ctx, inbox, buffer: PlaybackBuffer, poll_s: float = 0.02) -> None:
        super().__init__(ctx, inbox, None)
        self.buffer = buffer
        self.poll_s = poll_s
        self._queued_tags = 0
        self._was_playing = False

    def handle(self, msg: SynthesizedAudio) -> None:
        if msg.sample_rate != self.buffer.sample_rate:
            raise ValueError(
                f"playback: {msg.sample_rate} Hz audio for a {self.buffer.sample_rate} Hz device"
            )
        self.buffer.write(msg.samples, tag=msg)
        self._queued_tags += 1
        self._report()

    def timeout_s(self) -> float | None:
        # Poll the device-side report only while something is queued or playing.
        return self.poll_s if (self._queued_tags or self.buffer.playing) else None

    def on_timeout(self) -> None:
        self._report()

    def _report(self) -> None:
        tel = self.ctx.telemetry
        for played in self.buffer.take_started():
            self._queued_tags -= 1
            msg: SynthesizedAudio = played.tag
            tel.mark("first_playback", played.started_s)
            # Two ends of the same chunk: from its last source word (how fresh the end is) and
            # from its first source word (how long the earliest word it carries waited).
            wall = tel.wall_of_audio(msg.source_audio_end_s)
            lag = played.started_s - wall if wall is not None else None
            if lag is not None:
                tel.observe("source_to_playback_s", lag)
            wall_first = tel.wall_of_audio(msg.source_audio_start_s)
            if wall_first is not None:
                tel.observe("first_word_to_playback_s", played.started_s - wall_first)
            tel.observe("tts_to_playback_s", played.started_s - msg.created_s)
            if msg.utterance_end and lag is not None:
                # The end of a turn: what speculative turns shorten.
                tel.observe("turn_end_to_playback_s", lag)
            if msg.speculative_hit:
                tel.count("playback_speculative_chunks")
            self.ctx.publish(
                "playback_start",
                self.stage,
                segment_id=msg.segment_id,
                text=msg.text,
                seconds=msg.duration_s,
                lag_s=lag,
            )
        playing = self.buffer.playing
        if playing != self._was_playing:
            self.ctx.publish("activity", self.stage, active=playing, what="play")
            self._was_playing = playing

    stall_timeout_s = 3.0

    def flush(self) -> None:
        # Let the device play out everything that was committed: never cut committed audio.
        # But a device that stopped pulling (unplugged, failed) must not hang Stop forever.
        last_level, last_progress = self.buffer.buffered_s, self.ctx.clock()
        while self._queued_tags > 0 or self.buffer.buffered_s > 0:
            if self.ctx.cancelled.wait(self.poll_s):
                self.abort()
                return
            self._report()
            level = self.buffer.buffered_s
            if level < last_level or self.buffer.playing:
                last_level, last_progress = level, self.ctx.clock()
            elif self.ctx.clock() - last_progress > self.stall_timeout_s:
                raise RuntimeError(
                    f"output device stopped playing with {level:.1f} s of audio left"
                )
        self._report()

    def abort(self) -> None:
        dropped = self.buffer.clear()
        if dropped:
            self.decision(
                "discarded", "cancelled", seconds=round(dropped / self.buffer.sample_rate, 3)
            )
        self._queued_tags = 0
        if self._was_playing:
            self.ctx.publish("activity", self.stage, active=False, what="play")
            self._was_playing = False

    def finished(self) -> None:
        self.ctx.telemetry.count("playback_underruns", self.buffer.underruns)
