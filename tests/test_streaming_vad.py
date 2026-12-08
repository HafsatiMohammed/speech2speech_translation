"""Segmentation from probabilities (pure), the energy VAD, and Silero on real speech."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from s2st.streaming.config import VADConfig
from s2st.streaming.messages import EndpointReason, SpeechAudio, SpeechEnd, SpeechStart
from s2st.streaming.vad import EnergyVAD, Segmenter

FRAME = 512
FRAME_S = FRAME / 16_000  # 32 ms
ROOT = Path(__file__).resolve().parents[1]


def run(probs: list[float], cfg: VADConfig | None = None, flush: bool = True):
    """Feed one frame per probability; each frame's samples are its index (to trace them)."""
    seg = Segmenter(cfg or VADConfig(), "s")
    out = []
    for i, p in enumerate(probs):
        out += seg.push(np.full(FRAME, i, dtype=np.float32), p)
    if flush:
        out += seg.flush()
    return out, seg


def frames_of(messages) -> list[int]:
    """Frame indices forwarded as speech audio, in order."""
    idx = []
    for m in messages:
        if isinstance(m, SpeechAudio):
            idx += [int(v) for v in m.samples[::FRAME]]
    return idx


def frames(ms: float) -> int:
    return int(np.ceil(ms / 1000 / FRAME_S))


def test_silence_produces_nothing() -> None:
    out, _ = run([0.0] * 200)
    assert out == []


def test_short_blip_is_not_speech() -> None:
    cfg = VADConfig(min_speech_ms=200)
    out, _ = run([0.0] * 20 + [0.9] * 3 + [0.0] * 30, cfg)  # 96 ms of "speech"
    assert out == []


def test_onset_includes_pre_roll_and_streams_before_the_end() -> None:
    cfg = VADConfig(pre_roll_ms=300, min_speech_ms=200)
    probs = [0.0] * 30 + [0.9] * 40 + [0.0] * 30
    out, _ = run(probs, cfg, flush=False)
    start = out[0]
    assert isinstance(start, SpeechStart)
    pre = frames(300)
    assert start.audio_start_s == pytest.approx((30 - pre) * FRAME_S)
    fwd = frames_of(out)
    assert fwd[0] == 30 - pre  # pre-roll first
    # Audio is forwarded while speech continues: the first SpeechAudio comes long before SpeechEnd.
    first_audio = next(i for i, m in enumerate(out) if isinstance(m, SpeechAudio))
    end = next(i for i, m in enumerate(out) if isinstance(m, SpeechEnd))
    assert end - first_audio > 20


def test_trailing_pad_and_end_reason() -> None:
    cfg = VADConfig(end_of_speech_ms=350, trailing_pad_ms=100, pre_roll_ms=0)
    out, _ = run([0.9] * 30 + [0.0] * 40, cfg)
    end = [m for m in out if isinstance(m, SpeechEnd)]
    assert len(end) == 1 and end[0].reason == EndpointReason.SILENCE
    fwd = frames_of(out)
    assert fwd == list(range(30 + frames(100)))  # speech + exactly the pad
    assert end[0].audio_end_s == pytest.approx((30 + frames(100)) * FRAME_S)


def test_natural_pause_stays_inside_one_segment() -> None:
    cfg = VADConfig(end_of_speech_ms=350, pre_roll_ms=0)
    probs = [0.9] * 20 + [0.0] * frames(250) + [0.9] * 20 + [0.0] * 40
    out, _ = run(probs, cfg)
    assert sum(isinstance(m, SpeechStart) for m in out) == 1
    fwd = frames_of(out)
    assert fwd[: 40 + frames(250)] == list(range(40 + frames(250)))  # the pause was forwarded too


def test_hysteresis_keeps_mid_probabilities_in_speech() -> None:
    cfg = VADConfig(threshold=0.5, end_of_speech_ms=100, pre_roll_ms=0)
    out, _ = run(
        [0.9] * 10 + [0.4] * 20 + [0.9] * 5 + [0.0] * 20, cfg
    )  # 0.4 > 0.35 (neg threshold)
    assert sum(isinstance(m, SpeechStart) for m in out) == 1


def test_long_speech_is_split_without_losing_a_frame() -> None:
    cfg = VADConfig(max_segment_s=3.0, split_search_s=0.5, pre_roll_ms=0)
    n = frames(10_000)
    out, _ = run([0.9] * n + [0.0] * 30, cfg)
    starts = [m for m in out if isinstance(m, SpeechStart)]
    ends = [m for m in out if isinstance(m, SpeechEnd)]
    assert len(starts) >= 3
    assert all(s.continuation for s in starts[1:])
    assert [e.reason for e in ends[:-1]] == [EndpointReason.MAX_LENGTH] * (len(ends) - 1)
    assert frames_of(out)[:n] == list(range(n))  # contiguous, nothing dropped or repeated


def test_split_prefers_a_quiet_frame() -> None:
    cfg = VADConfig(max_segment_s=3.0, split_search_s=1.0, pre_roll_ms=0, end_of_speech_ms=500)
    quiet_at = frames(2500)
    probs = [0.9] * quiet_at + [0.1] + [0.9] * 200
    out, _ = run(probs, cfg)
    first_end = next(m for m in out if isinstance(m, SpeechEnd))
    assert first_end.reason == EndpointReason.MAX_LENGTH
    assert first_end.audio_end_s == pytest.approx((quiet_at + 1) * FRAME_S)


def test_flush_closes_an_open_segment_with_stop() -> None:
    out, seg = run([0.9] * 30, VADConfig(pre_roll_ms=0), flush=True)
    assert isinstance(out[-1], SpeechEnd) and out[-1].reason == EndpointReason.STOP
    assert frames_of(out) == list(range(30))
    assert not seg.in_speech


def test_sequence_numbers_are_contiguous() -> None:
    out, _ = run([0.0] * 5 + [0.9] * 30 + [0.0] * 30 + [0.9] * 30)
    assert [m.seq for m in out] == list(range(len(out)))


def test_echo_boost_raises_the_threshold_while_playing() -> None:
    playing = {"on": True}
    seg = Segmenter(
        VADConfig(threshold=0.5, pre_roll_ms=0, min_speech_ms=32),
        "s",
        threshold_boost=lambda: 0.3 if playing["on"] else 0.0,
    )
    out = []
    for _ in range(10):
        out += seg.push(np.zeros(FRAME, np.float32), 0.6)  # quiet speech-like (echo) while playing
    assert out == []
    playing["on"] = False
    out += seg.push(np.zeros(FRAME, np.float32), 0.6)
    assert isinstance(out[0], SpeechStart)


def test_energy_vad() -> None:
    vad = EnergyVAD(0.02)
    assert vad(np.zeros(512, np.float32)) == 0.0
    assert vad(np.full(512, 0.1, np.float32)) == 1.0


def _silero():
    pytest.importorskip("onnxruntime")
    from s2st.streaming.vad import SileroVAD, find_silero_model

    try:
        find_silero_model()
    except Exception:  # no local model and no network
        pytest.skip("Silero model not available")
    return SileroVAD()


def test_silero_detects_real_speech_and_ignores_silence() -> None:
    vad = _silero()
    from s2st.audio import load_audio, resample

    path = ROOT / "data/test_audio/en/1510.wav"
    if not path.exists():
        pytest.skip("test audio not downloaded (scripts/get_test_audio.py)")
    speech = resample(load_audio(path), 16_000).samples
    probs = [vad(speech[i : i + 512]) for i in range(0, len(speech) - 512, 512)]
    assert max(probs) > 0.9 and np.mean(np.array(probs) > 0.5) > 0.5
    vad.reset()
    silence = [vad(np.zeros(512, np.float32)) for _ in range(50)]
    assert max(silence) < 0.2


def test_silero_state_is_reset_between_sessions() -> None:
    vad = _silero()
    rng = np.random.default_rng(1)
    x = (0.05 * rng.standard_normal(512 * 20)).astype(np.float32)
    first = [vad(x[i : i + 512]) for i in range(0, len(x), 512)]
    vad.reset()
    second = [vad(x[i : i + 512]) for i in range(0, len(x), 512)]
    assert first == pytest.approx(second)
