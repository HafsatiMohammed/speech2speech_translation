"""Rolling-window recognition: stable prefixes, revisions, trimming, no duplicates."""

from __future__ import annotations

import numpy as np

from s2st.backends.fake import FakeASR, FakeToneASR, tone_speech, tone_word_text
from s2st.streaming.config import ASRCommitConfig
from s2st.streaming.messages import EndpointReason
from s2st.streaming.policies.asr import LocalAgreementPolicy, make_commitment_policy
from s2st.streaming.recognizer import StreamingRecognizer
from s2st.types import Audio, Transcript

SR = 16_000


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def feed(rec: StreamingRecognizer, samples: np.ndarray, step_s: float, clock: Clock, start_s=0.0):
    """Append audio step by step, running inference after each step. Returns committed texts."""
    rec.start_segment(start_s, False)
    step = int(step_s * SR)
    commits = []
    for i in range(0, len(samples), step):
        rec.append(samples[i : i + step], start_s + i / SR)
        clock.t += step_s
        commits += [w.text for w in rec.step().decision.commit]
    commits += [w.text for w in rec.finalize(EndpointReason.SILENCE).decision.commit]
    return commits


def test_tone_speech_is_recognized_exactly_once_in_order() -> None:
    clock = Clock()
    cfg = ASRCommitConfig(agreement=2)
    rec = StreamingRecognizer(FakeToneASR(), cfg, make_commitment_policy(cfg), "fr", clock=clock)
    ks = list(range(30))
    committed = feed(rec, tone_speech(ks).samples, 0.3, clock)
    assert committed == [tone_word_text(k) for k in ks]


def test_words_are_committed_before_the_segment_ends() -> None:
    clock = Clock()
    cfg = ASRCommitConfig(agreement=2)
    rec = StreamingRecognizer(FakeToneASR(), cfg, make_commitment_policy(cfg), "fr", clock=clock)
    audio = tone_speech(list(range(20))).samples
    rec.start_segment(0.0, False)
    early = []
    for i in range(0, len(audio), int(0.3 * SR)):
        rec.append(audio[i : i + int(0.3 * SR)], i / SR)
        early += rec.step().decision.commit
    assert len(early) >= 15  # most words committed while "speaking"


def test_long_speech_trims_the_buffer_without_duplicates_or_gaps() -> None:
    clock = Clock()
    cfg = ASRCommitConfig(agreement=2, buffer_trim_s=3.0, keep_context_s=1.0)
    rec = StreamingRecognizer(FakeToneASR(), cfg, make_commitment_policy(cfg), "fr", clock=clock)
    ks = [k % 60 for k in range(150)]  # 45 s of continuous speech
    audio = tone_speech(ks).samples
    max_buffer = 0.0
    rec.start_segment(0.0, False)
    committed = []
    step = int(0.4 * SR)
    for i in range(0, len(audio), step):
        rec.append(audio[i : i + step], i / SR)
        committed += [w.text for w in rec.step().decision.commit]
        max_buffer = max(max_buffer, rec.buffer_s)
    committed += [w.text for w in rec.finalize(EndpointReason.SILENCE).decision.commit]
    assert committed == [tone_word_text(k) for k in ks]
    assert max_buffer < 6.0  # bounded, although the segment is 45 s long


def test_committed_times_are_monotonic() -> None:
    clock = Clock()
    cfg = ASRCommitConfig()
    rec = StreamingRecognizer(FakeToneASR(), cfg, make_commitment_policy(cfg), "fr", clock=clock)
    feed(rec, tone_speech(list(range(25))).samples, 0.25, clock)
    ends = [w.end_s for w in rec.committed]
    assert ends == sorted(ends)
    assert all(
        a.end_s <= b.start_s + 1e-9 for a, b in zip(rec.committed, rec.committed[1:], strict=False)
    )


def test_counted_mode_with_a_plain_asr() -> None:
    clock = Clock()
    cfg = ASRCommitConfig(agreement=2)
    rec = StreamingRecognizer(
        FakeASR(words_per_second=2.5), cfg, LocalAgreementPolicy(cfg), "fr", clock=clock
    )
    assert not rec.timestamped
    committed = feed(rec, np.zeros(int(6 * SR), np.float32), 0.4, clock)
    assert committed == [f"w{i}" for i in range(15)]


class ScriptedASR:
    """Returns a fixed sequence of hypotheses, one per call (then repeats the last)."""

    sample_rate = SR

    def __init__(self, hypotheses: list[str]) -> None:
        self.hypotheses = hypotheses
        self.calls = 0

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        text = self.hypotheses[min(self.calls, len(self.hypotheses) - 1)]
        self.calls += 1
        return Transcript(text, language or "und")


def test_revisions_are_not_committed_and_commits_are_never_rewritten() -> None:
    clock = Clock()
    cfg = ASRCommitConfig(agreement=2)
    asr = ScriptedASR(
        [
            "I scream",
            "ice cream is",
            "ice cream is nice",
            "Ice-cream was nice today",  # revises the committed "is": must not change what was sent
            "ice cream is nice today",
        ]
    )
    rec = StreamingRecognizer(asr, cfg, LocalAgreementPolicy(cfg), "en", clock=clock)
    rec.start_segment(0.0, False)
    sent = []
    for _ in range(5):
        rec.append(np.zeros(int(0.5 * SR), np.float32), 0.0)
        sent.append([w.text for w in rec.step().decision.commit])
    sent.append([w.text for w in rec.finalize(EndpointReason.SILENCE).decision.commit])
    flat = [w for s in sent for w in s]
    assert sent[0] == []  # one hypothesis: nothing agreed
    assert sent[1] == []  # "I scream" vs "ice cream": revised, not committed
    assert flat[:3] == ["ice", "cream", "is"]
    assert flat == ["ice", "cream", "is", "nice", "today"]
    assert len(flat) == len(set(flat))
