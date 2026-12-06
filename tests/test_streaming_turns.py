"""Speculative turns: start the end of an utterance early, play it only once the turn is over.

Three layers, as for the rest of the streaming code:
- the segmenter's pause logic, from probabilities (pure);
- the recognizer's speculative finalize;
- whole sessions with fake models: lossless with or without misses, results reused,
  and the end of a turn played sooner.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from s2st.backends.fake import FakeToneASR, FakeTranslator, FakeTTS, tone_speech, tone_word_text
from s2st.streaming.audio_io import RecordingSink, WavFileSource
from s2st.streaming.config import ASRCommitConfig, TurnConfig, VADConfig, profile_config
from s2st.streaming.messages import (
    EndpointReason,
    SpeechAudio,
    SpeechEnd,
    TurnCandidate,
    TurnResumed,
)
from s2st.streaming.policies.asr import make_commitment_policy
from s2st.streaming.recognizer import StreamingRecognizer
from s2st.streaming.session import StreamingSession
from s2st.streaming.telemetry import EventBus
from s2st.streaming.turn import FixedTurnDetector, whisper_features
from s2st.streaming.vad import EnergyVAD, Segmenter

FRAME = 512
FRAME_S = FRAME / 16_000
SR = 16_000
TIMEOUT = 60

VAD = VADConfig(end_of_speech_ms=350, trailing_pad_ms=100, pre_roll_ms=0, min_speech_ms=64)
SPEC = TurnConfig(speculate=True, speculate_after_ms=200, incomplete_end_ms=1000)


def frames(ms: float) -> int:
    return int(np.ceil(ms / 1000 / FRAME_S))


def run(probs, turn=SPEC, detector=None, flush=True):
    seg = Segmenter(VAD, "s", turn=turn, turn_detector=detector)
    out = []
    for i, p in enumerate(probs):
        out += seg.push(np.full(FRAME, i, dtype=np.float32), p)
    if flush:
        out += seg.flush()
    return out


def frames_of(messages) -> list[int]:
    idx = []
    for m in messages:
        if isinstance(m, SpeechAudio):
            idx += [int(v) for v in m.samples[::FRAME]]
    return idx


def kinds(messages) -> list[str]:
    return [type(m).__name__ for m in messages if not isinstance(m, SpeechAudio)]


# --- segmenter ------------------------------------------------------------------------------


def test_candidate_comes_after_the_pad_and_the_end_confirms_it() -> None:
    out = run([0.9] * 30 + [0.0] * 40)
    assert kinds(out) == ["SpeechStart", "TurnCandidate", "SpeechEnd"]
    cand = next(m for m in out if isinstance(m, TurnCandidate))
    end = next(m for m in out if isinstance(m, SpeechEnd))
    # All of the segment's audio, pad included, precedes the candidate...
    before = out[: out.index(cand)]
    assert frames_of(before) == list(range(30 + frames(100)))
    # ...and nothing is sent twice: the end adds no audio.
    assert frames_of(out) == list(range(30 + frames(100)))
    assert cand.probability is None  # no detector: confirmed by silence alone
    assert end.turn_id == cand.turn_id and end.reason == EndpointReason.SILENCE
    assert end.audio_end_s == pytest.approx(cand.audio_end_s)
    assert [m.seq for m in out] == list(range(len(out)))


def test_resumed_speech_loses_the_turn_but_no_audio() -> None:
    pause = frames(260)  # longer than speculate_after_ms, shorter than end_of_speech_ms
    out = run([0.9] * 20 + [0.0] * pause + [0.9] * 20 + [0.0] * 40)
    assert kinds(out) == [
        "SpeechStart",
        "TurnCandidate",
        "TurnResumed",
        "TurnCandidate",
        "SpeechEnd",
    ]
    total = 20 + pause + 20 + frames(100)
    assert frames_of(out) == list(range(total))  # contiguous: the pause stays in the segment
    resumed = next(m for m in out if isinstance(m, TurnResumed))
    first = next(m for m in out if isinstance(m, TurnCandidate))
    assert resumed.turn_id == first.turn_id
    # TurnResumed precedes the rest of the held pause frames.
    after = out[out.index(resumed) + 1]
    assert isinstance(after, SpeechAudio) and int(after.samples[0]) == 20 + frames(100)
    end = next(m for m in out if isinstance(m, SpeechEnd))
    assert end.turn_id == first.turn_id + 1
    assert [m.seq for m in out] == list(range(len(out)))


def test_detector_saying_complete_ends_the_segment_at_once() -> None:
    detector = FixedTurnDetector(0.9)
    out = run([0.9] * 30 + [0.0] * 40, detector=detector, flush=False)
    i_cand = next(i for i, m in enumerate(out) if isinstance(m, TurnCandidate))
    assert isinstance(out[i_cand + 1], SpeechEnd)  # same frame: no wait for end_of_speech_ms
    assert out[i_cand].probability == pytest.approx(0.9)
    assert out[i_cand + 1].turn_probability == pytest.approx(0.9)
    assert frames_of(out) == list(range(30 + frames(100)))
    assert len(detector.calls) == 1


def test_detector_saying_incomplete_extends_the_pause() -> None:
    detector = FixedTurnDetector(0.1)
    pause = frames(700)  # would end the segment without a detector (350 ms)
    out = run([0.9] * 20 + [0.0] * pause + [0.9] * 20 + [0.0] * 60, detector=detector)
    names = kinds(out)
    assert names.count("SpeechStart") == 1  # one segment: the pause did not end it
    assert names[:3] == ["SpeechStart", "TurnCandidate", "TurnResumed"]
    end = next(m for m in out if isinstance(m, SpeechEnd))
    # The final pause ends only after incomplete_end_ms.
    last_speech = 20 + pause + 20
    assert end.audio_end_s == pytest.approx((last_speech + frames(100)) * FRAME_S)
    assert frames_of(out) == list(range(last_speech + frames(100)))
    assert len(detector.calls) == 2


def test_detector_hears_the_turn_from_its_start() -> None:
    detector = FixedTurnDetector(0.9)
    run([0.0] * 10 + [0.9] * 30 + [0.0] * 20, detector=detector)
    # From the onset (pre-roll is 0 here) through the pause so far.
    assert detector.calls == [(30 + frames(200)) * FRAME]


def test_no_speculation_when_disabled_or_too_late() -> None:
    probs = [0.9] * 30 + [0.0] * 40
    assert kinds(run(probs, turn=TurnConfig(speculate=False))) == ["SpeechStart", "SpeechEnd"]
    late = TurnConfig(speculate=True, speculate_after_ms=400)  # after end_of_speech_ms
    assert kinds(run(probs, turn=late)) == ["SpeechStart", "SpeechEnd"]


def test_flush_with_an_open_turn_confirms_it() -> None:
    out = run([0.9] * 30 + [0.0] * 8)  # candidate at 7 frames, then the stream ends
    assert kinds(out) == ["SpeechStart", "TurnCandidate", "SpeechEnd"]
    end = out[-1]
    assert end.reason == EndpointReason.STOP and end.turn_id == 0
    assert frames_of(out) == list(range(30 + frames(100)))


# --- recognizer -----------------------------------------------------------------------------


def test_speculate_predicts_finalize_and_saves_its_inference() -> None:
    cfg = ASRCommitConfig()
    rec = StreamingRecognizer(FakeToneASR(), cfg, make_commitment_policy(cfg), "fr")
    audio = tone_speech(list(range(6))).samples
    rec.start_segment(0.0, False)
    rec.append(audio[: len(audio) // 2], 0.0)
    rec.step()
    rec.append(audio[len(audio) // 2 :], len(audio) // 2 / SR)
    committed_before = list(rec.committed)
    spec = rec.speculate()
    assert spec.ran_inference
    assert rec.committed == committed_before  # nothing committed by speculating
    final = rec.finalize(EndpointReason.SILENCE)
    assert not final.ran_inference  # reused the speculative decode
    assert [w.text for w in final.decision.commit] == [w.text for w in spec.decision.commit]
    assert [w.text for w in rec.committed] == [tone_word_text(k) for k in range(6)]


# --- sessions -------------------------------------------------------------------------------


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


def session_for(
    audio, *, speculate=True, detector=None, translator=None, tts=None, realtime=False, speed=1.0
):
    bus = EventBus()
    rec = Recorder(bus)
    overrides = {"turn.speculate": speculate}
    session = StreamingSession(
        asr=FakeToneASR(),
        translator=translator or FakeTranslator(),
        tts=tts or FakeTTS(),
        vad=EnergyVAD(),
        turn_detector=detector,
        source=WavFileSource.from_array(audio, SR, realtime=realtime, speed=speed),
        sink=RecordingSink(24_000, realtime=realtime),
        cfg=profile_config("balanced", overrides),
        source_language="fr",
        target_language="en",
        bus=bus,
        realtime=realtime and speed == 1.0,
    )
    return session, rec


def target_of(ks):
    text = " ".join(tone_word_text(k) for k in ks)
    return FakeTranslator().translate(text, "fr", "en").text.split()


def played(rec) -> list[str]:
    return [w for e in rec.of("playback_start") for w in e.data["text"].split()]


def silence(s: float) -> np.ndarray:
    return np.zeros(int(s * SR), np.float32)


def test_confirmed_turns_reuse_speculative_results_and_lose_nothing() -> None:
    # Real time (sped up): in a fast replay the SpeechEnd is already queued behind the
    # candidate, and every stage rightly skips speculating.
    ks_a, ks_b = list(range(10)), list(range(10, 18))
    audio = np.concatenate(
        [tone_speech(ks_a).samples, silence(0.8), tone_speech(ks_b).samples, silence(0.8)]
    )
    session, rec = session_for(audio, realtime=True, speed=2.0)
    assert session.run_until_done(TIMEOUT)
    assert session.state == "stopped", rec.of("error")
    assert played(rec) == target_of(ks_a + ks_b)
    c = session.telemetry.summary()["counters"]
    assert c["turn_candidates"] == c["turn_confirmed"] == 2
    assert c.get("turn_resumed", 0) == 0
    assert c["mt_speculation_hits"] >= 2
    assert c["tts_speculation_hits"] >= 2
    assert c["playback_speculative_chunks"] >= 2


def test_lost_turns_are_discarded_and_nothing_is_played_twice() -> None:
    # 250 ms gaps: long enough to speculate, too short to end the segment.
    parts = []
    for i in range(4):
        parts += [tone_speech(list(range(4 * i, 4 * i + 4))).samples, silence(0.19)]
    audio = np.concatenate(parts + [silence(0.8)])
    session, rec = session_for(audio, realtime=True, speed=2.0)
    assert session.run_until_done(TIMEOUT)
    assert played(rec) == target_of(range(16))
    c = session.telemetry.summary()["counters"]
    assert c["turn_resumed"] >= 2
    assert c["turn_confirmed"] == 1


def test_speculation_does_not_change_what_is_said() -> None:
    """Same words committed, translated and played, once each, in order. (Where commits are
    cut may move: the turn ends at a different time, and timing drives the policies.)"""
    ks = list(range(12)) + [None] + list(range(12, 20))
    audio = tone_speech(ks).samples
    outs = []
    for speculate in (False, True):
        session, rec = session_for(
            audio, speculate=speculate, detector=FixedTurnDetector(0.8), realtime=True, speed=2.0
        )
        assert session.run_until_done(TIMEOUT)
        outs.append(
            (
                [w for e in rec.of("transcript_commit") for w in e.data["text"].split()],
                [w for e in rec.of("translation_commit") for w in e.data["text"].split()],
                played(rec),
            )
        )
    assert outs[0] == outs[1]
    assert outs[1][2] == target_of([k for k in ks if k is not None])


def test_the_end_of_a_turn_plays_sooner() -> None:
    """Slow MT and TTS, real time: speculation (plus a detector that ends the turn at
    200 ms instead of 350) must shorten the time from the last word to its playback."""
    audio = np.concatenate([silence(0.3), tone_speech(list(range(6))).samples, silence(1.5)])
    lags = {}
    for speculate in (False, True):
        session, _ = session_for(
            audio,
            speculate=speculate,
            detector=FixedTurnDetector(0.9),
            translator=FakeTranslator(seconds_per_word=0.04),
            tts=FakeTTS(rtf=0.25),
            realtime=True,
        )
        assert session.run_until_done(TIMEOUT)
        series = session.telemetry.summary()["series"]
        lags[speculate] = series["turn_end_to_playback_s"]["p50"]
    assert lags[True] < lags[False] - 0.1, lags


def test_after_an_incomplete_verdict_the_confirmed_turn_plays_at_once() -> None:
    """The detector says "not done", so the pause must reach incomplete_end_ms. Meanwhile
    ASR, MT and TTS all run ahead of time; when the turn is confirmed, it plays at once."""
    audio = np.concatenate([silence(0.3), tone_speech(list(range(6))).samples, silence(2.0)])
    session, rec = session_for(
        audio,
        detector=FixedTurnDetector(0.1),
        translator=FakeTranslator(seconds_per_word=0.04),
        tts=FakeTTS(rtf=0.25),  # 0.45 s to synthesize this turn
        realtime=True,
    )
    assert session.run_until_done(TIMEOUT)
    end = rec.of("speech_end")[0].at_s
    assert rec.of("playback_start")[-1].at_s - end < 0.15
    c = session.telemetry.summary()["counters"]
    assert c["turn_extended"] == 1
    assert c["tts_speculation_hits"] == c["tts_phrases"] == 1


# --- Smart Turn front end -------------------------------------------------------------------


def test_whisper_features_match_transformers() -> None:
    transformers = pytest.importorskip("transformers")
    fe = transformers.WhisperFeatureExtractor(chunk_length=8)
    rng = np.random.default_rng(0)
    for n in (40_000, 128_000, 150_000):
        audio = (0.1 * rng.standard_normal(n) * np.sin(np.arange(n) / 300)).astype(np.float32)
        x = audio[-128_000:]
        x = np.pad(x, (128_000 - len(x), 0))
        ref = fe(
            x,
            sampling_rate=16_000,
            return_tensors="np",
            padding="max_length",
            max_length=128_000,
            truncation=True,
            do_normalize=True,
        ).input_features
        assert np.abs(whisper_features(audio) - ref).max() < 1e-4
