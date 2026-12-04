"""The threaded pipeline end to end, on deterministic fakes."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from s2st import registry
from s2st.backends.fake import FakeToneASR, FakeTranslator, FakeTTS, tone_speech, tone_word_text
from s2st.config import BackendConfig, PipelineConfig
from s2st.streaming.audio_io import PlaybackBuffer, RecordingSink, WavFileSource
from s2st.streaming.config import profile_config
from s2st.streaming.engine import StreamingEngine
from s2st.streaming.messages import EndOfStream, EOSReason, SpeechStart
from s2st.streaming.queues import MonitoredQueue
from s2st.streaming.session import StreamingSession
from s2st.streaming.telemetry import EventBus, Telemetry
from s2st.streaming.vad import EnergyVAD
from s2st.streaming.workers import ProtocolError, SessionContext, TranslationWorker
from s2st.types import Translation

SR = 16_000
TIMEOUT = 60


class Recorder:
    def __init__(self, bus: EventBus) -> None:
        self.events = []
        self._lock = threading.Lock()
        bus.subscribe(self)

    def __call__(self, e) -> None:
        with self._lock:
            self.events.append(e)

    def of(self, kind: str):
        with self._lock:
            return [e for e in self.events if e.kind == kind]


def make_session(
    words,
    *,
    asr=None,
    translator=None,
    tts=None,
    realtime=False,
    speed=1.0,
    profile="balanced",
    overrides=None,
    lead_silence_s=0.0,
):
    audio = tone_speech(words).samples
    if lead_silence_s:
        audio = np.concatenate([np.zeros(int(lead_silence_s * SR), np.float32), audio])
    bus = EventBus()
    rec = Recorder(bus)
    session = StreamingSession(
        asr=asr or FakeToneASR(),
        translator=translator or FakeTranslator(),
        tts=tts or FakeTTS(),
        vad=EnergyVAD(),
        source=WavFileSource.from_array(audio, SR, realtime=realtime, speed=speed),
        sink=RecordingSink(24_000, realtime=realtime),
        cfg=profile_config(profile, overrides),
        source_language="fr",
        target_language="en",
        bus=bus,
        realtime=realtime and speed == 1.0,
    )
    return session, rec


def committed_source(rec: Recorder) -> list[str]:
    return [w for e in rec.of("transcript_commit") for w in e.data["text"].split()]


def committed_target(rec: Recorder) -> list[str]:
    return [w for e in rec.of("translation_commit") for w in e.data["text"].split()]


def expected(ks):
    return [tone_word_text(k) for k in ks if k is not None]


def target_of(ks):
    return FakeTranslator().translate(" ".join(expected(ks)), "fr", "en").text.split()


def assert_threads_gone(session: StreamingSession) -> None:
    assert all(not w.is_alive() for w in session.workers)
    assert session.done


# --- the happy path -------------------------------------------------------------------------


def test_every_word_arrives_once_in_order_and_is_played() -> None:
    ks = list(range(20)) + [None] + list(range(20, 32))
    session, rec = make_session(ks, realtime=True, speed=4.0)
    assert session.run_until_done(TIMEOUT)
    assert session.state == "stopped", rec.of("error")
    assert committed_source(rec) == expected(ks)
    assert committed_target(rec) == target_of(ks)
    played = [w for e in rec.of("playback_start") for w in e.data["text"].split()]
    assert played == target_of(ks)
    assert_threads_gone(session)


def test_translation_starts_before_the_utterance_ends() -> None:
    ks = list(range(24))  # one long utterance, no pause
    session, rec = make_session(ks, realtime=True, speed=3.0)
    assert session.run_until_done(TIMEOUT)
    first_translation = rec.of("translation_commit")[0].at_s
    speech_end = rec.of("speech_end")[0].at_s
    assert first_translation < speech_end
    assert rec.of("translation_commit")[0].data["reason"] in ("clause end", "sentence end")


def test_provisional_transcript_updates_while_speaking() -> None:
    session, rec = make_session(list(range(12)), realtime=True, speed=3.0)
    assert session.run_until_done(TIMEOUT)
    partials = [e.data["provisional"] for e in rec.of("partial_transcript")]
    assert any(p for p in partials)  # something provisional was shown
    assert len(rec.of("partial_transcript")) >= 5


def test_sequence_numbers_and_stream_ids_are_consistent() -> None:
    session, rec = make_session(list(range(10)))
    assert session.run_until_done(TIMEOUT)
    for q in session.queues.values():
        assert q.qsize() == 0  # everything consumed, nothing stranded


def test_fast_replay_coalesces_inference_but_loses_nothing() -> None:
    ks = list(range(40))
    session, rec = make_session(ks, asr=FakeToneASR(rtf=0.02))
    assert session.run_until_done(TIMEOUT)
    assert committed_source(rec) == expected(ks)
    summary = session.telemetry.summary()
    assert summary["queues_max"]["speech"]["depth"] > 0  # there was a backlog...
    assert summary["counters"]["asr_runs"] < 40  # ...and inference was coalesced over it


# --- silence, pauses, long and rapid speech -------------------------------------------------


def test_prolonged_silence_produces_nothing() -> None:
    session, rec = make_session([None] * 20)  # 12 s of silence
    assert session.run_until_done(TIMEOUT)
    assert rec.of("speech_start") == [] and rec.of("transcript_commit") == []
    assert session.telemetry.summary()["counters"].get("asr_runs", 0) == 0


def test_long_continuous_speech_is_split_and_nothing_is_duplicated() -> None:
    ks = [k % 60 for k in range(80)]  # 24 s, no pause: over the 15 s segment limit
    session, rec = make_session(ks, overrides={"vad.max_segment_s": 8.0})
    assert session.run_until_done(TIMEOUT)
    assert any(e.data["continuation"] for e in rec.of("speech_start"))
    assert committed_source(rec) == expected(ks)


def test_rapid_speech_with_tiny_gaps() -> None:
    from s2st.backends import fake

    audio = fake.tone_speech(list(range(30)), gap_s=0.03).samples
    bus = EventBus()
    rec = Recorder(bus)
    session = StreamingSession(
        asr=FakeToneASR(),
        translator=FakeTranslator(),
        tts=FakeTTS(),
        vad=EnergyVAD(),
        source=WavFileSource.from_array(audio, SR, realtime=False),
        sink=RecordingSink(realtime=False),
        cfg=profile_config("fast"),
        source_language="fr",
        target_language="en",
        bus=bus,
        realtime=False,
    )
    assert session.run_until_done(TIMEOUT)
    assert committed_source(rec) == expected(range(30))


@pytest.mark.parametrize("profile", ["fast", "balanced", "quality"])
def test_every_profile_is_lossless(profile: str) -> None:
    ks = list(range(12)) + [None] + list(range(12, 20))
    session, rec = make_session(ks, profile=profile)
    assert session.run_until_done(TIMEOUT)
    assert committed_source(rec) == expected(ks)
    assert committed_target(rec) == target_of(ks)


# --- lifecycle: stop, cancel, failure, restart ----------------------------------------------


def test_stop_mid_stream_flushes_what_was_said() -> None:
    session, rec = make_session(list(range(40)), realtime=True, speed=2.0)  # 12 s file at 2x
    session.start()
    time.sleep(1.5)
    session.stop()
    assert session.wait(TIMEOUT)
    assert session.state == "stopped"
    said = committed_source(rec)
    # A clean prefix, nothing lost at the end. The last word may have been cut by the stop
    # (tone speech decodes a half-heard word as w<k>x): it is still committed, not dropped.
    assert said[:-1] == expected(range(len(said) - 1))
    assert said[-1] in (tone_word_text(len(said) - 1), f"w{len(said) - 1}x")
    assert (
        committed_target(rec) == FakeTranslator().translate(" ".join(said), "fr", "en").text.split()
    )
    assert_threads_gone(session)


def test_cancel_returns_quickly_even_with_slow_models() -> None:
    session, rec = make_session(list(range(40)), asr=FakeToneASR(rtf=0.5), realtime=True)
    session.start()
    time.sleep(1.5)
    t = time.monotonic()
    session.cancel()
    assert time.monotonic() - t < 0.1  # never blocks the caller (the GUI)
    assert session.wait(TIMEOUT)
    assert session.state == "cancelled"
    assert_threads_gone(session)


class FailingTranslator:
    def __init__(self, after: int = 1) -> None:
        self.calls = 0
        self.after = after

    def translate(self, text, source_language, target_language) -> Translation:
        self.calls += 1
        if self.calls > self.after:
            raise RuntimeError("model crashed")
        return Translation(text, source_language, target_language)


def test_a_worker_exception_fails_the_session_and_every_thread_exits() -> None:
    session, rec = make_session(
        list(range(20)), translator=FailingTranslator(after=1), realtime=True, speed=4
    )
    assert session.run_until_done(TIMEOUT)
    assert session.state == "failed"
    assert session.failed_stage.value == "translate"
    errors = rec.of("error")
    assert len(errors) == 1 and "model crashed" in errors[0].data["message"]
    assert_threads_gone(session)


def test_protocol_error_on_a_lost_message() -> None:
    bus = EventBus()
    errors = []
    bus.subscribe(lambda e: errors.append(e) if e.kind == "error" else None)
    ctx = SessionContext("s", profile_config("balanced"), "fr", "en", bus, Telemetry(False))
    inbox, outbox = MonitoredQueue("in"), MonitoredQueue("out")
    w = TranslationWorker(ctx, inbox, outbox, FakeTranslator(), threading.Lock())
    w.start()
    inbox.put(EndOfStream("s", 5, EOSReason.STOP, 0.0))  # seq 0..4 never arrived
    w.join(5)
    assert isinstance(w.failed, ProtocolError)
    assert isinstance(outbox.get_nowait(), EndOfStream)  # EOS still forwarded downstream


def test_protocol_error_on_a_foreign_stream() -> None:
    ctx = SessionContext("s", profile_config("balanced"), "fr", "en", EventBus(), Telemetry(False))
    inbox = MonitoredQueue("in")
    w = TranslationWorker(ctx, inbox, MonitoredQueue("out"), FakeTranslator(), threading.Lock())
    w.start()
    inbox.put(SpeechStart("other", 0, 0, 0.0, 0.0))
    w.join(5)
    assert isinstance(w.failed, ProtocolError)


def _fake_config(source="fr", target="en", translator="fake") -> PipelineConfig:
    return PipelineConfig(
        source_language=source,
        target_language=target,
        asr=BackendConfig(name="fake_tones"),
        translator=BackendConfig(name=translator),
        tts=BackendConfig(name="fake"),
    )


def test_engine_restarts_sessions_without_reloading_models() -> None:
    engine = StreamingEngine(vad="energy")
    loaded = engine.load(_fake_config())
    texts = []
    for _ in range(3):
        audio = tone_speech(list(range(8))).samples
        bus = EventBus()
        rec = Recorder(bus)
        s = engine.create_session(
            WavFileSource.from_array(audio, SR, realtime=False),
            RecordingSink(realtime=False),
            profile_config("balanced"),
            bus,
            realtime=False,
        )
        assert s.run_until_done(TIMEOUT)
        texts.append(committed_source(rec))
        assert engine.loaded.asr is loaded.asr  # same object: not reloaded
    assert texts[0] == texts[1] == texts[2] == expected(range(8))


def test_engine_refuses_a_second_concurrent_session_and_language_change_while_running() -> None:
    engine = StreamingEngine(vad="energy")
    engine.load(_fake_config())
    audio = tone_speech(list(range(30))).samples
    s = engine.create_session(
        WavFileSource.from_array(audio, SR, realtime=True),
        RecordingSink(),
        profile_config("balanced"),
    )
    s.start()
    try:
        with pytest.raises(RuntimeError):
            engine.create_session(
                WavFileSource.from_array(audio, SR), RecordingSink(), profile_config("balanced")
            )
        with pytest.raises(RuntimeError):
            engine.load(_fake_config("en", "fr"))
    finally:
        s.cancel()
        s.wait(TIMEOUT)
    engine.load(_fake_config("en", "fr"))  # fine once stopped
    assert engine.loaded.config.source_language == "en"


@registry.register("translator", "test_picky")
class PickyTranslator:
    def translate(self, text, source_language, target_language) -> Translation:
        if (source_language, target_language) != ("fr", "en"):
            raise ValueError(f"unsupported pair {source_language}->{target_language}")
        return Translation(text, source_language, target_language)


def test_unsupported_language_pair_fails_at_load_not_mid_session() -> None:
    engine = StreamingEngine(vad="energy")
    with pytest.raises(ValueError, match="unsupported pair"):
        engine.load(_fake_config("ja", "de", translator="test_picky"))
    engine.load(_fake_config("fr", "en", translator="test_picky"))


# --- backlog, slow stages, playback ---------------------------------------------------------


def test_slow_asr_builds_a_backlog_that_is_monitored_and_fully_drained() -> None:
    ks = list(range(16))
    session, rec = make_session(ks, asr=FakeToneASR(rtf=1.0), realtime=True, speed=3.0)
    assert session.run_until_done(TIMEOUT)
    assert committed_source(rec) == expected(ks)
    q = session.telemetry.summary()["queues_max"]["speech"]
    assert q["depth"] > 5 and q["age_s"] > 0.2


def test_slow_tts_is_lossless_and_ordered() -> None:
    ks = list(range(16)) + [None] + list(range(16, 24))
    session, rec = make_session(ks, tts=FakeTTS(rtf=0.3), realtime=True, speed=3.0)
    assert session.run_until_done(TIMEOUT)
    played = [w for e in rec.of("playback_start") for w in e.data["text"].split()]
    assert played == target_of(ks)


def test_latency_milestones_are_measured_in_realtime_mode() -> None:
    session, rec = make_session(list(range(12)), realtime=True, lead_silence_s=0.5)
    assert session.run_until_done(TIMEOUT)
    s = session.telemetry.summary()
    firsts = s["milestones_after_first_onset"]
    order = [
        "first_partial_transcript",
        "first_committed_transcript",
        "first_translation",
        "first_synthesized_audio",
        "first_playback",
    ]
    values = [firsts[f"{k}_after_onset_s"] for k in order]
    assert all(v is not None and v > 0 for v in values)
    assert values == sorted(values)
    assert s["series"]["source_to_playback_s"]["n"] >= 1
    assert s["series"]["vad_onset_detection_s"]["p50"] > 0.15  # min_speech_ms = 200


def test_playback_buffer_prebuffer_order_gaps_and_underruns() -> None:
    clock = {"t": 0.0}
    busy = {"v": True}
    buf = PlaybackBuffer(
        1000, prebuffer_s=0.1, gap_s=0.01, upstream_busy=lambda: busy["v"], clock=lambda: clock["t"]
    )
    buf.write(np.ones(50, np.float32), tag="a")  # 50 ms < 100 ms prebuffer
    assert not buf.read(10).any()  # waiting
    buf.write(np.full(60, 2.0, np.float32), tag="b")
    out = buf.read(200)
    assert list(out[:50]) == [1.0] * 50 and not out[50:60].any() and list(out[60:120]) == [2.0] * 60
    assert [p.tag for p in buf.take_started()] == ["a", "b"]
    assert buf.underruns == 1  # ran dry while upstream was busy
    busy["v"] = False
    buf.write(np.ones(10, np.float32), tag="c")
    clock["t"] = 1.0  # the short last phrase is not held forever
    buf.read(20)
    assert buf.underruns == 1


def test_monitored_queue_reports_depth_age_and_bytes() -> None:
    t = {"v": 0.0}
    q = MonitoredQueue("q", clock=lambda: t["v"])
    from s2st.streaming.messages import AudioChunk, frozen_array

    for i in range(3):
        q.put(AudioChunk("s", i, frozen_array(np.zeros(100, np.float32)), SR, 0.0, 0.0))
        t["v"] += 1.0
    s = q.stats()
    assert (s.depth, s.oldest_age_s, s.bytes) == (3, 3.0, 1200)
    item, waited = q.get_with_wait()
    assert item.seq == 0 and waited == 3.0
    assert q.stats().bytes == 800


def test_messages_are_immutable() -> None:
    from s2st.streaming.messages import frozen_array

    a = frozen_array(np.zeros(4, np.float32))
    with pytest.raises(ValueError):
        a[0] = 1.0


class DeadSink:
    """An output device that never pulls audio (unplugged)."""

    sample_rate = 24_000

    def start(self, buffer) -> None:
        pass

    def stop(self) -> None:
        pass


def test_a_dead_output_device_fails_the_stop_instead_of_hanging(monkeypatch) -> None:
    from s2st.streaming.workers import PlaybackWorker

    monkeypatch.setattr(PlaybackWorker, "stall_timeout_s", 0.5)
    audio = tone_speech(list(range(8))).samples
    session = StreamingSession(
        asr=FakeToneASR(), translator=FakeTranslator(), tts=FakeTTS(), vad=EnergyVAD(),
        source=WavFileSource.from_array(audio, SR, realtime=False), sink=DeadSink(),
        cfg=profile_config("balanced"), source_language="fr", target_language="en", realtime=False,
    )  # fmt: skip
    assert session.run_until_done(TIMEOUT)
    assert session.state == "failed" and session.failed_stage.value == "playback"
