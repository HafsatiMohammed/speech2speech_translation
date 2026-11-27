"""Config, registry, audio I/O and tracing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from s2st import registry
from s2st.audio import load_audio, resample, save_wav, tone
from s2st.cli import main
from s2st.config import PipelineConfig
from s2st.timing import Trace
from s2st.types import Audio

FAKE_CONFIG = Path(__file__).parent.parent / "configs" / "fake.yaml"
MINIMAL = {
    "source_language": "fr",
    "target_language": "en",
    "asr": {"name": "fake"},
    "translator": {"name": "fake"},
    "tts": {"name": "fake"},
}


def test_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate({**MINIMAL, "target_langauge": "en"})


def test_unknown_backend_error_says_where_to_put_it() -> None:
    with pytest.raises(registry.UnknownBackendError, match="backends/nope.py"):
        registry.build("asr", "nope")


def test_registering_the_same_name_twice_fails() -> None:
    registry.build("asr", "fake")  # make sure the fake module has registered itself
    with pytest.raises(ValueError, match="already registered"):
        registry.register("asr", "fake")(object)


def test_audio_rejects_stereo_and_wrong_dtype() -> None:
    with pytest.raises(ValueError, match="mono"):
        Audio(np.zeros((10, 2), dtype=np.float32), 16_000)
    with pytest.raises(ValueError, match="float32"):
        Audio(np.zeros(10, dtype=np.float64), 16_000)


def test_wav_round_trip(tmp_path: Path) -> None:
    original = tone(0.5)
    save_wav(tmp_path / "a.wav", original)
    loaded = load_audio(tmp_path / "a.wav")

    assert loaded.sample_rate == original.sample_rate
    np.testing.assert_allclose(loaded.samples, original.samples, atol=1e-4)  # 16-bit quantization


def test_resample_preserves_duration() -> None:
    out = resample(tone(1.0, sample_rate=44_100), 16_000)

    assert out.sample_rate == 16_000
    assert out.duration_s == pytest.approx(1.0, abs=1e-3)
    assert out.samples.dtype == np.float32


def test_trace_uses_the_injected_clock() -> None:
    ticks = iter([0.0, 1.5, 2.0, 2.25])
    trace = Trace(clock=lambda: next(ticks))

    with trace.span("a"):
        pass
    with trace.span("b"):
        pass

    assert [(s.name, s.duration_s) for s in trace.spans] == [("a", 1.5), ("b", 0.25)]
    assert trace.total_s == 2.25


def test_trace_records_a_span_even_when_the_stage_raises() -> None:
    trace = Trace()
    with pytest.raises(RuntimeError), trace.span("boom"):
        raise RuntimeError

    assert [s.name for s in trace.spans] == ["boom"]


def test_cli_run_writes_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    save_wav(tmp_path / "in.wav", tone(2.0))

    code = main(
        ["run", str(tmp_path / "in.wav"), str(tmp_path / "out.wav"), "--config", str(FAKE_CONFIG)]
    )

    assert code == 0
    assert load_audio(tmp_path / "out.wav").duration_s == pytest.approx(1.5)
    assert "RTF" in capsys.readouterr().out
