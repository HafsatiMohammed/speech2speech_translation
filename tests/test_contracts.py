"""Contract tests: what any backend must do to be pluggable.

When you write a real backend (M1), add one line to the matching *_CASES list,
marked slow, and run `pytest -m slow`. If these pass, the pipeline will accept
it. If a real model cannot satisfy a contract, that is a finding: either the
adapter must absorb the difference or the contract was wrong. Write it down.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from s2st import registry
from s2st.audio import tone
from s2st.ports import ASR, TTS, Translator
from s2st.types import Audio, Transcript, Translation

# Each case is (backend name, constructor params). Real models are marked slow
# and are skipped, not failed, when their library is not installed.
slow = pytest.mark.slow
ASR_CASES = [
    pytest.param(("fake", {}), id="fake"),
    pytest.param(("faster_whisper", {"model": "small"}), id="faster-whisper", marks=slow),
    pytest.param(("nano_parakeet", {}), id="parakeet-tdt", marks=slow),
    pytest.param(
        ("nemo", {"model": "nvidia/parakeet-unified-en-0.6b"}), id="parakeet-unified", marks=slow
    ),
    pytest.param(
        ("nemo", {"model": "nvidia/nemotron-speech-streaming-en-0.6b"}),
        id="nemotron-en",
        marks=slow,
    ),
    pytest.param(
        ("nemo", {"model": "oruk/orukeet", "checkpoint_filename": "orukeet-v0.1.0.nemo"}),
        id="orukeet",
        marks=slow,
    ),
    pytest.param(("nemotron_farsi", {}), id="nemotron-farsi", marks=slow),
    pytest.param(("paraformer", {}), id="paraformer", marks=slow),
    pytest.param(("qwen3_asr", {}), id="qwen3-asr-hf", marks=slow),
    pytest.param(("qwen_asr", {"model": "atlasia/moulsot.v0.3"}), id="qwen-moulsot", marks=slow),
    pytest.param(
        ("qwen_asr", {"model": "fihriaLab/fihrIA-ASR-0.6B", "model_language": "auto"}),
        id="qwen-fihria",
        marks=slow,
    ),
    pytest.param(("lightning_whisper_mlx", {}), id="lightning-whisper-mlx", marks=slow),
    pytest.param(
        ("mlx_stt", {"generate_kwargs": {"temperature": 0.0}}), id="mlx-whisper", marks=slow
    ),
    pytest.param(
        ("mlx_stt", {"model": "mlx-community/parakeet-tdt-0.6b-v3", "pass_language": False}),
        id="mlx-parakeet",
        marks=slow,
    ),
    pytest.param(
        ("mlx_stt", {"model": "atlasia/moulsot.v0.3", "pass_language": False}),
        id="mlx-moulsot",
        marks=slow,
    ),
    pytest.param(
        ("mlx_stt", {"model": "fihriaLab/fihrIA-ASR-0.6B", "pass_language": False}),
        id="mlx-fihria",
        marks=slow,
    ),
    pytest.param(
        ("mlx_stt", {"model": "fihriaLab/fihrIA-ASR-1.7B", "pass_language": False}),
        id="mlx-fihria-1.7b",
        marks=slow,
    ),
]


@dataclass(frozen=True)
class MTSample:
    """What to ask a translator case. Several backends do one direction only."""

    source: str = "fr"
    target: str = "en"
    text: str = "bonjour tout le monde"
    refuses: tuple[str, str] | None = None
    """A pair the backend must reject with ValueError; None if it supports every pair."""


FR_EN = MTSample()
EN_ARY = MTSample("en", "ary", "Hello, how are you today?")
ARY_EN = MTSample("ary", "en", "التلفون ديالي طاح و تهرس")
ARY_JA = MTSample("ary", "ja", "التلفون ديالي طاح و تهرس")

# Each translator case is ((backend name, constructor params), MTSample).
NLLB = {"name": "nllb", "params": {}}
TRANSLATOR_CASES = [
    pytest.param((("fake", {}), FR_EN), id="fake"),
    pytest.param((("nllb", {}), replace(FR_EN, refuses=("en", "tlh"))), id="nllb", marks=slow),
    pytest.param((("marian", {}), replace(EN_ARY, refuses=("fr", "en"))), id="terjman", marks=slow),
    pytest.param(
        (("prompted_lm", {}), replace(FR_EN, refuses=("en", "ary"))), id="hy-mt3", marks=slow
    ),
    pytest.param(
        (("translategemma", {}), replace(FR_EN, refuses=("en", "ary"))),
        id="translategemma",
        marks=slow,
    ),
    pytest.param(
        (
            ("prompted_lm", {"model": "MBZUAI-Paris/Atlas-Chat-2B"}),
            replace(ARY_EN, refuses=("en", "fr")),
        ),
        id="atlas-chat",
        marks=slow,
    ),
    pytest.param(
        (("pivot", {"first": NLLB, "second": NLLB, "pivot_language": "en"}), ARY_JA),
        id="pivot-nllb",
        marks=slow,
    ),
]


@dataclass(frozen=True)
class TTSSample:
    """What to say to a TTS case. Several models cannot speak English."""

    language: str = "en"
    text: str = "hello world"
    word: str = "hello"
    """A short input; the length test compares it with the word said twelve times."""


EN = TTSSample()
ARY = TTSSample("ary", "التلفون ديالي طاح", "سلام")
JA = TTSSample("ja", "こんにちは、世界。", "こんにちは")
FR = TTSSample("fr", "bonjour tout le monde", "bonjour")
AR = TTSSample("ar", "مرحبا بالعالم", "مرحبا")

# Zero-shot Darija reference: a clip and its exact transcript.
ROOT = Path(__file__).resolve().parents[1]
DARIJA_REF = {
    "reference_audio": str(ROOT / "sample.wav"),
    "reference_text": (ROOT / "data" / "darija_ref.txt").read_text(encoding="utf-8").strip(),
}

# A real OpenAI-compatible server for openai_speech: mlx-audio's, serving Qwen3-TTS.
# src/test_asr_backends.sh starts it for the openai-speech extra.
OPENAI_SPEECH_LOCAL = {
    "base_url": os.environ.get("S2ST_OPENAI_SPEECH_URL", "http://127.0.0.1:8765/v1"),
    "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "voice": "aiden",
    "api_key_env": None,
    "response_format": "wav",
    "sample_rate": 24_000,
    "languages": {"en": "english", "fr": "french"},
    "language_field": "lang_code",
    "extra_body": {"seed": 0},
    "timeout": 300,
}

# Each TTS case is ((backend name, constructor params), TTSSample).
TTS_CASES = [
    pytest.param((("fake", {}), EN), id="fake"),
    pytest.param((("kokoro", {}), EN), id="kokoro", marks=slow),
    pytest.param((("kittentts", {}), EN), id="kittentts", marks=slow),
    pytest.param(
        (("kittentts", {"model": "KittenML/kitten-tts-2-mini"}), FR),
        id="kittentts-2-mini",
        marks=slow,
    ),
    pytest.param((("pocket_tts", {}), EN), id="pocket-tts", marks=slow),
    pytest.param(
        (("pocket_tts", {"language": "fr", "voice": "fantine"}), FR), id="pocket-tts-fr", marks=slow
    ),
    pytest.param((("mms_tts", {}), EN), id="mms-tts", marks=slow),
    pytest.param((("mms_tts", {"language": "ar"}), AR), id="mms-tts-ara", marks=slow),
    pytest.param((("mlx_tts", {}), EN), id="mlx-qwen3-tts", marks=slow),
    pytest.param((("phonon", {}), EN), id="phonon", marks=slow),
    pytest.param((("chattts", {}), EN), id="chattts", marks=slow),
    pytest.param((("omnivoice", {"device": "mps"}), EN), id="omnivoice", marks=slow),
    pytest.param(
        (("omnivoice", {"device": "mps", **DARIJA_REF}), ARY), id="omnivoice-ary", marks=slow
    ),
    pytest.param((("irodori_tts", {}), JA), id="irodori-tts", marks=slow),
    pytest.param((("habibi", DARIJA_REF), ARY), id="habibi", marks=slow),
    pytest.param(
        (("habibi", {"checkpoint": "Unified", "dialect": "MAR", **DARIJA_REF}), ARY),
        id="habibi-unified",
        marks=slow,
    ),
    pytest.param((("openai_speech", OPENAI_SPEECH_LOCAL), EN), id="openai-speech", marks=slow),
]


def _build(kind: registry.Kind, request: pytest.FixtureRequest):  # noqa: ANN202
    name, params = request.param
    try:
        return registry.build(kind, name, **params)
    except registry.MissingDependencyError as exc:
        pytest.skip(str(exc))


@pytest.fixture(params=ASR_CASES)
def asr(request: pytest.FixtureRequest) -> ASR:
    return _build("asr", request)


# Module scope: a translator is loaded once for all its contract tests, not once per test.
@pytest.fixture(params=TRANSLATOR_CASES, scope="module")
def translator_case(request: pytest.FixtureRequest) -> tuple[Translator, MTSample]:
    backend, mt_sample = request.param
    try:
        return registry.build("translator", backend[0], **backend[1]), mt_sample
    except _MISSING as exc:
        pytest.skip(str(exc))


@pytest.fixture
def translator(translator_case: tuple[Translator, MTSample]) -> Translator:
    return translator_case[0]


@pytest.fixture
def mt_sample(translator_case: tuple[Translator, MTSample]) -> MTSample:
    return translator_case[1]


# registry.py raises UnknownBackendError for a missing package; MissingDependencyError,
# which _build catches, is not defined there. TTS cases skip on whichever exists.
_MISSING = getattr(registry, "MissingDependencyError", registry.UnknownBackendError)


@pytest.fixture(params=TTS_CASES)
def tts_case(request: pytest.FixtureRequest) -> tuple[TTS, TTSSample]:
    backend, sample = request.param
    try:
        return registry.build("tts", backend[0], **backend[1]), sample
    except _MISSING as exc:
        pytest.skip(str(exc))


@pytest.fixture
def tts(tts_case: tuple[TTS, TTSSample]) -> TTS:
    return tts_case[0]


@pytest.fixture
def sample(tts_case: tuple[TTS, TTSSample]) -> TTSSample:
    return tts_case[1]


class TestASRContract:
    def test_satisfies_port(self, asr: ASR) -> None:
        assert isinstance(asr, ASR)
        assert asr.sample_rate > 0

    def test_returns_transcript_in_requested_language(self, asr: ASR) -> None:
        out = asr.transcribe(tone(2.0, asr.sample_rate), language="fr")
        assert isinstance(out, Transcript)
        assert out.language == "fr"

    def test_rejects_wrong_sample_rate(self, asr: ASR) -> None:
        with pytest.raises(ValueError):
            asr.transcribe(tone(1.0, asr.sample_rate + 1), language="fr")

    def test_survives_silence_and_empty_input(self, asr: ASR) -> None:
        silence = Audio(np.zeros(asr.sample_rate, dtype=np.float32), asr.sample_rate)
        empty = Audio(np.zeros(0, dtype=np.float32), asr.sample_rate)
        assert isinstance(asr.transcribe(silence, language="fr"), Transcript)
        assert isinstance(asr.transcribe(empty, language="fr"), Transcript)

    def test_is_deterministic(self, asr: ASR) -> None:
        audio = tone(2.0, asr.sample_rate)
        assert asr.transcribe(audio, language="fr") == asr.transcribe(audio, language="fr")


class TestTranslatorContract:
    def test_satisfies_port(self, translator: Translator) -> None:
        assert isinstance(translator, Translator)

    def test_returns_translation_with_language_tags(
        self, translator: Translator, mt_sample: MTSample
    ) -> None:
        out = translator.translate(mt_sample.text, mt_sample.source, mt_sample.target)
        assert isinstance(out, Translation)
        assert (out.source_language, out.target_language) == (mt_sample.source, mt_sample.target)
        assert out.text.strip()

    def test_empty_in_empty_out(self, translator: Translator, mt_sample: MTSample) -> None:
        assert translator.translate("", mt_sample.source, mt_sample.target).text == ""

    def test_is_deterministic(self, translator: Translator, mt_sample: MTSample) -> None:
        args = (mt_sample.text, mt_sample.source, mt_sample.target)
        assert translator.translate(*args) == translator.translate(*args)

    def test_unsupported_pair_raises_value_error(
        self, translator: Translator, mt_sample: MTSample
    ) -> None:
        if mt_sample.refuses is None:
            pytest.skip("this case supports every pair")
        with pytest.raises(ValueError):
            translator.translate(mt_sample.text, *mt_sample.refuses)


class TestTTSContract:
    def test_satisfies_port(self, tts: TTS) -> None:
        assert isinstance(tts, TTS)
        assert tts.sample_rate > 0

    def test_returns_valid_audio(self, tts: TTS, sample: TTSSample) -> None:
        out = tts.synthesize(sample.text, sample.language)
        assert isinstance(out, Audio)
        assert out.sample_rate == tts.sample_rate
        assert out.duration_s > 0
        assert np.isfinite(out.samples).all()
        assert np.abs(out.samples).max() <= 1.0

    def test_empty_text_gives_empty_audio(self, tts: TTS, sample: TTSSample) -> None:
        assert tts.synthesize("", sample.language).duration_s == 0

    def test_more_text_gives_more_audio(self, tts: TTS, sample: TTSSample) -> None:
        short = tts.synthesize(sample.word, sample.language)
        long = tts.synthesize(f"{sample.word} " * 12, sample.language)
        assert long.duration_s > 2 * short.duration_s
