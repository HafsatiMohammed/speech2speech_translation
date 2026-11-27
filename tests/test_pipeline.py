from __future__ import annotations

from pathlib import Path

import pytest

from s2st.audio import tone
from s2st.backends.fake import FakeASR, FakeTranslator, FakeTTS
from s2st.config import load_config
from s2st.pipeline import CascadePipeline

FAKE_CONFIG = Path(__file__).parent.parent / "configs" / "fake.yaml"


@pytest.fixture
def pipeline() -> CascadePipeline:
    return CascadePipeline(FakeASR(), FakeTranslator(), FakeTTS(), "fr", "en")


def test_end_to_end_with_fakes(pipeline: CascadePipeline) -> None:
    result = pipeline.run(tone(2.0))  # 2 s at 2.5 words/s -> 5 words

    assert result.transcript.text == "w0 w1 w2 w3 w4"
    assert result.translation.text == "w0_en w1_en w2_en w3_en w4_en"
    assert result.audio.sample_rate == 24_000
    assert result.audio.duration_s == pytest.approx(5 * (0.25 + 0.05))


def test_trace_has_one_span_per_stage_in_order(pipeline: CascadePipeline) -> None:
    result = pipeline.run(tone(1.0))

    assert [s.name for s in result.trace.spans] == ["resample", "asr", "translate", "tts"]
    assert result.trace.total_s >= sum(s.duration_s for s in result.trace.spans) * 0.99


def test_input_is_resampled_to_the_asr_rate(pipeline: CascadePipeline) -> None:
    result = pipeline.run(tone(2.0, sample_rate=44_100))

    assert result.transcript.text == "w0 w1 w2 w3 w4"
    assert result.input_duration_s == pytest.approx(2.0)


def test_simulated_model_latency_shows_up_in_the_right_span() -> None:
    slow_asr = CascadePipeline(FakeASR(rtf=0.1), FakeTranslator(), FakeTTS(), "fr", "en")

    result = slow_asr.run(tone(1.0))

    assert result.trace.duration_s("asr") >= 0.1
    assert result.trace.duration_s("tts") < 0.05
    assert result.rtf >= 0.1


def test_from_config_builds_the_same_pipeline() -> None:
    result = CascadePipeline.from_config(load_config(FAKE_CONFIG)).run(tone(2.0))

    assert result.translation.target_language == "en"
    assert result.translation.text.endswith("w4_en")
