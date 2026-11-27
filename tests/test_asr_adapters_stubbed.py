"""Adapter glue, tested with each model library replaced by a stand-in.

What this proves: the guards (sample rate, empty input), the language mapping
and the output parsing of every ASR adapter. What it cannot prove: that the
real library behaves like the stand-in. That is the job of the slow contract
tests, which need the weights.

The stand-ins are installed per test and removed afterwards, together with the
adapter module that was imported against them, so they never leak into the slow
tests of the same session.
"""

from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

from s2st import registry
from s2st.audio import tone
from s2st.types import Audio

CALLS: list[dict[str, Any]] = []
"""Every call an adapter makes into a stand-in library, in order."""


def _module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _record(fn: str, **kwargs: Any) -> None:
    CALLS.append({"fn": fn, **kwargs})


def _torch() -> types.ModuleType:
    @contextmanager
    def inference_mode() -> Iterator[None]:
        yield

    cuda = types.SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False)
    return _module(
        "torch",
        cuda=cuda,
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        inference_mode=inference_mode,
    )


# --- stand-ins, one builder per backend: {module name: module} ---------------------------------


def _faster_whisper() -> dict[str, types.ModuleType]:
    class WhisperModel:
        def __init__(self, model: str, **kwargs: Any) -> None:
            _record("load", model=model, **kwargs)

        def transcribe(self, samples: np.ndarray, **kwargs: Any) -> tuple[Any, Any]:
            _record("transcribe", samples=samples, **kwargs)
            segments = (types.SimpleNamespace(text=t) for t in (" bonjour ", " le monde "))
            return segments, types.SimpleNamespace(language="fr")

    return {"faster_whisper": _module("faster_whisper", WhisperModel=WhisperModel)}


def _nano_parakeet() -> dict[str, types.ModuleType]:
    class Model:
        def transcribe(self, samples: np.ndarray) -> str:
            _record("transcribe", samples=samples)
            return " bonjour le monde "

    def from_pretrained(model_name: str, device: str) -> Model:
        _record("load", model=model_name, device=device)
        return Model()

    return {
        "torch": _torch(),
        "nano_parakeet": _module("nano_parakeet", from_pretrained=from_pretrained),
    }


class _NemoModel:
    def __init__(self) -> None:
        self.encoder = types.SimpleNamespace(
            set_default_att_context_size=lambda size: _record("att_context", size=size),
            get_initial_cache_state=lambda batch_size: ["c0", "c1", "c2"],
            streaming_cfg=types.SimpleNamespace(drop_extra_pre_encoded=2),
        )

    def to(self, *args: Any, **kwargs: Any) -> _NemoModel:
        _record("to", args=args, **kwargs)
        return self

    def eval(self) -> _NemoModel:
        return self

    def transcribe(self, audio: list[np.ndarray], **kwargs: Any) -> list[Any]:
        _record("transcribe", samples=audio[0], **kwargs)
        return [types.SimpleNamespace(text=" bonjour le monde ")]

    def change_decoding_strategy(self, cfg: Any) -> None:
        _record("decoding", cfg=cfg)

    def set_inference_prompt(self, prompt: str) -> None:
        _record("prompt", prompt=prompt)

    def conformer_stream_step(self, **kwargs: Any) -> tuple[Any, ...]:
        _record("step", **kwargs)
        step = sum(c["fn"] == "step" for c in CALLS)
        return ("pred", [types.SimpleNamespace(text=f" partial {step} ")], "c0", "c1", "c2", "hyp")


def _nemo() -> dict[str, types.ModuleType]:
    class ASRModel:
        @staticmethod
        def from_pretrained(model_name: str) -> _NemoModel:
            _record("from_pretrained", model=model_name)
            return _NemoModel()

        @staticmethod
        def restore_from(path: str, map_location: str) -> _NemoModel:
            _record("restore_from", path=path, map_location=map_location)
            return _NemoModel()

    class Buffer:
        def __init__(self, model: Any, **kwargs: Any) -> None:
            self._left = 0

        def append_audio(self, samples: np.ndarray, stream_id: int) -> None:
            _record("append_audio", samples=samples)

        def __iter__(self) -> Iterator[tuple[str, str]]:
            for self._left in (1, 0):
                yield "chunk", "length"

        def is_buffer_empty(self) -> bool:
            return self._left == 0

    def hf_hub_download(repo: str, filename: str, revision: str | None = None) -> str:
        _record("download", repo=repo, filename=filename, revision=revision)
        return f"/cache/{filename}"

    names = [
        "nemo",
        "nemo.collections",
        "nemo.collections.asr",
        "nemo.collections.asr.parts",
        "nemo.collections.asr.parts.submodules",
        "nemo.collections.asr.parts.utils",
    ]
    return {
        **{n: _module(n) for n in names},
        "torch": _torch(),
        "nemo.collections.asr.models": _module("nemo.collections.asr.models", ASRModel=ASRModel),
        "nemo.collections.asr.parts.submodules.rnnt_decoding": _module(
            "rnnt_decoding", RNNTDecodingConfig=lambda **kw: kw
        ),
        "nemo.collections.asr.parts.utils.streaming_utils": _module(
            "streaming_utils", CacheAwareStreamingAudioBuffer=Buffer
        ),
        "omegaconf": _module("omegaconf", OmegaConf=types.SimpleNamespace(structured=lambda c: c)),
        "huggingface_hub": _module("huggingface_hub", hf_hub_download=hf_hub_download),
    }


def _lightning_whisper_mlx() -> dict[str, types.ModuleType]:
    class LightningWhisperMLX:
        def __init__(self, **kwargs: Any) -> None:
            _record("load", **kwargs)

        def transcribe(self, samples: np.ndarray, language: str | None = None) -> dict[str, str]:
            _record("transcribe", samples=samples, language=language)
            return {"text": " bonjour le monde ", "language": "fr"}

    return {
        "lightning_whisper_mlx": _module(
            "lightning_whisper_mlx", LightningWhisperMLX=LightningWhisperMLX
        )
    }


def _mlx_stt() -> dict[str, types.ModuleType]:
    class Model:
        def generate(self, audio: Any, **kwargs: Any) -> Any:
            _record("transcribe", samples=audio, **kwargs)
            if self.qwen:  # what fihrIA really returns through mlx-audio
                return types.SimpleNamespace(text=MLX_QWEN_RAW[0], language=[None])
            return types.SimpleNamespace(text=" bonjour le monde ", language="fr")

    def load_model(name: str) -> Model:
        _record("load", model=name)
        model = Model()
        model.qwen = "moulsot" in name or "fihrIA" in name
        if "whisper" in name:
            # What mlx-audio does when the repo has no preprocessor_config.json.
            model._processor = "bundled" if "bundled" in name else None
        return model

    def from_pretrained(repo: str) -> str:
        _record("processor", repo=repo)
        return f"processor from {repo}"

    processor = types.SimpleNamespace(from_pretrained=from_pretrained)
    return {
        "mlx": _module("mlx"),
        "mlx.core": _module("mlx.core", array=lambda samples: samples),
        "mlx_audio": _module("mlx_audio"),
        "mlx_audio.stt": _module("mlx_audio.stt"),
        "mlx_audio.stt.utils": _module("mlx_audio.stt.utils", load_model=load_model),
        "transformers": _module("transformers", WhisperProcessor=processor),
    }


def _paraformer() -> dict[str, types.ModuleType]:
    class AutoModel:
        def __init__(self, **kwargs: Any) -> None:
            _record("load", **kwargs)

        def generate(self, input: np.ndarray) -> list[dict[str, str]]:  # noqa: A002
            _record("transcribe", samples=input)
            return [{"text": " 你 好 世 界 "}]

    return {"torch": _torch(), "funasr": _module("funasr", AutoModel=AutoModel)}


MLX_QWEN_RAW = ["language Darija bonjour le monde"]
"""What a Qwen3-ASR fine-tune returns through mlx-audio when it detects the language."""

QWEN_RAW = ["language French<asr_text>bonjour le monde"]
"""What the stand-in Qwen models emit when no language is forced. Tests may replace [0]."""


def _qwen3_asr() -> dict[str, types.ModuleType]:
    class Inputs(dict):
        def to(self, *args: Any) -> Inputs:
            return self

    class Processor:
        def apply_transcription_request(self, **request: Any) -> Inputs:
            _record("transcribe", samples=request["audio"], language=request.get("language"))
            return Inputs(input_ids=np.zeros((1, 3)))

        def decode(self, ids: Any, return_format: str) -> list[Any]:
            if return_format == "parsed":
                return [{"language": "French", "transcription": "bonjour le monde"}]
            return [" bonjour le monde "]

    class Model:
        def to(self, device: str) -> Model:
            return self

        def eval(self) -> Model:
            return self

        def generate(self, **kwargs: Any) -> np.ndarray:
            _record("generate", do_sample=kwargs["do_sample"])
            return np.zeros((1, 8))

    auto_processor = types.SimpleNamespace(from_pretrained=lambda model, revision=None: Processor())
    auto_model = types.SimpleNamespace(
        from_pretrained=lambda model, revision=None, dtype=None: Model()
    )
    processing = _module(
        "processing_qwen3_asr", LANGUAGE_CODE_TO_NAME={"fr": "French", "ar": "Arabic"}
    )
    return {
        "torch": _torch(),
        "transformers": _module(
            "transformers", AutoProcessor=auto_processor, AutoModelForMultimodalLM=auto_model
        ),
        "transformers.models": _module("transformers.models"),
        "transformers.models.qwen3_asr": _module("transformers.models.qwen3_asr"),
        "transformers.models.qwen3_asr.processing_qwen3_asr": processing,
    }


def _qwen_asr() -> dict[str, types.ModuleType]:
    class Model:
        def transcribe(self, audio: tuple[np.ndarray, int], language: str | None) -> list[Any]:
            _record("transcribe", samples=audio[0], rate=audio[1], language=language)
            if language is None:
                return [types.SimpleNamespace(text=QWEN_RAW[0], language="")]
            return [types.SimpleNamespace(text=" bonjour le monde ", language=language)]

    class Qwen3ASRModel:
        @staticmethod
        def from_pretrained(model: str, **kwargs: Any) -> Model:
            _record("load", model=model, **kwargs)
            return Model()

    return {"torch": _torch(), "qwen_asr": _module("qwen_asr", Qwen3ASRModel=Qwen3ASRModel)}


STUBS: dict[str, Callable[[], dict[str, types.ModuleType]]] = {
    "faster_whisper": _faster_whisper,
    "nano_parakeet": _nano_parakeet,
    "nemo": _nemo,
    "nemotron_farsi": _nemo,
    "lightning_whisper_mlx": _lightning_whisper_mlx,
    "mlx_stt": _mlx_stt,
    "paraformer": _paraformer,
    "qwen3_asr": _qwen3_asr,
    "qwen_asr": _qwen_asr,
}
EXPECTED_TEXT = {"paraformer": "你好世界", "nemotron_farsi": "partial 2"}


@pytest.fixture
def build(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    """build(backend, **params) -> adapter instance, wired to stand-in libraries."""
    imported: list[str] = []

    def _build(backend: str, **params: Any) -> Any:
        for name, module in STUBS[backend]().items():
            monkeypatch.setitem(sys.modules, name, module)
        for name in (backend, "nemo"):
            # Force a fresh import bound to the stand-ins, even if the real one was loaded.
            sys.modules.pop(f"s2st.backends.{name}", None)
            registry._REGISTRY["asr"].pop(name, None)
            imported.append(f"s2st.backends.{name}")
        return registry.build("asr", backend, **params)

    CALLS.clear()
    QWEN_RAW[0] = "language French<asr_text>bonjour le monde"
    MLX_QWEN_RAW[0] = "language Darija bonjour le monde"
    snapshot = {kind: dict(entries) for kind, entries in registry._REGISTRY.items()}
    monkeypatch.setattr(registry, "_REGISTRY", snapshot)
    yield _build
    for module in imported:
        sys.modules.pop(module, None)


def _calls(fn: str) -> list[dict[str, Any]]:
    return [c for c in CALLS if c["fn"] == fn]


# --- rules every adapter must follow -----------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(STUBS))
class TestEveryAdapter:
    def test_rejects_wrong_sample_rate(self, build: Callable[..., Any], backend: str) -> None:
        with pytest.raises(ValueError, match="16000 Hz"):
            build(backend).transcribe(tone(1.0, 8_000), language="fr")

    def test_empty_audio_never_reaches_the_model(
        self, build: Callable[..., Any], backend: str
    ) -> None:
        asr = build(backend)
        CALLS.clear()
        out = asr.transcribe(Audio(np.zeros(0, dtype=np.float32), 16_000), language="fr")

        assert (out.text, out.language) == ("", "fr")
        assert not _calls("transcribe") and not _calls("append_audio")

    def test_passes_samples_through_and_strips_the_text(
        self, build: Callable[..., Any], backend: str
    ) -> None:
        audio = tone(1.0)
        out = build(backend).transcribe(audio, language="fr")

        sent = (_calls("transcribe") or _calls("append_audio"))[0]["samples"]
        assert sent is audio.samples
        assert out.text == EXPECTED_TEXT.get(backend, "bonjour le monde")
        assert out.language == "fr"


# --- behaviour specific to one adapter ---------------------------------------------------------


def test_faster_whisper_decodes_deterministically(build: Callable[..., Any]) -> None:
    build("faster_whisper").transcribe(tone(1.0), language="fr")

    call = _calls("transcribe")[0]
    assert call["temperature"] == 0.0
    assert call["language"] == "fr"


def test_nemo_uses_from_pretrained_by_default(build: Callable[..., Any]) -> None:
    build("nemo", model="nvidia/parakeet-unified-en-0.6b")

    assert _calls("from_pretrained")[0]["model"] == "nvidia/parakeet-unified-en-0.6b"
    assert not _calls("download")


def test_nemo_restores_a_named_checkpoint_file(build: Callable[..., Any]) -> None:
    build("nemo", model="oruk/orukeet", checkpoint_filename="orukeet-v0.1.0.nemo")

    assert _calls("download")[0]["filename"] == "orukeet-v0.1.0.nemo"
    assert _calls("restore_from")[0]["path"] == "/cache/orukeet-v0.1.0.nemo"
    assert not _calls("from_pretrained")


def test_nemotron_farsi_streams_with_the_prompt_and_carries_state(
    build: Callable[..., Any],
) -> None:
    asr = build("nemotron_farsi")
    out = asr.transcribe(tone(1.0))

    assert _calls("att_context")[0]["size"] == [56, 13]
    assert {c["prompt"] for c in _calls("prompt")} == {"fa-IR"}
    first, second = _calls("step")
    assert (first["drop_extra_pre_encoded"], second["drop_extra_pre_encoded"]) == (0, 2)
    assert (first["keep_all_outputs"], second["keep_all_outputs"]) == (False, True)
    assert (first["previous_hypotheses"], second["previous_hypotheses"]) == (None, "hyp")
    assert out.text == "partial 2"
    assert out.language == "fa"


def test_lightning_whisper_reports_the_detected_language(build: Callable[..., Any]) -> None:
    assert build("lightning_whisper_mlx").transcribe(tone(1.0)).language == "fr"


def test_mlx_stt_language_options(build: Callable[..., Any]) -> None:
    build("mlx_stt").transcribe(tone(1.0), language="fr")
    build("mlx_stt", pass_language=False).transcribe(tone(1.0), language="fr")
    build("mlx_stt", model_language="Arabic").transcribe(tone(1.0), language="ary")

    sent = [c.get("language") for c in _calls("transcribe")]
    assert sent == ["fr", None, "Arabic"]


def test_mlx_stt_strips_the_leaked_language_prefix(build: Callable[..., Any]) -> None:
    asr = build("mlx_stt", model="fihriaLab/fihrIA-ASR-0.6B", pass_language=False)

    detected = asr.transcribe(tone(1.0))
    requested = asr.transcribe(tone(1.0), language="ary")

    assert (detected.text, detected.language) == ("bonjour le monde", "ary")
    assert (requested.text, requested.language) == ("bonjour le monde", "ary")
    assert [c.get("language") for c in _calls("transcribe")] == [None, None]


@pytest.mark.parametrize(
    "raw",
    ["language Darija<asr_text>bonjour le monde", "  language Darija   bonjour le monde "],
)
def test_mlx_stt_strips_both_prefix_forms(build: Callable[..., Any], raw: str) -> None:
    MLX_QWEN_RAW[0] = raw
    asr = build("mlx_stt", model="fihriaLab/fihrIA-ASR-0.6B", pass_language=False)

    assert asr.transcribe(tone(1.0)).text == "bonjour le monde"


def test_mlx_stt_never_strips_whisper_or_parakeet_text(build: Callable[..., Any]) -> None:
    MLX_QWEN_RAW[0] = "language models are fun"
    asr = build("mlx_stt", model="mlx-community/parakeet-tdt-0.6b-v3", pass_language=False)

    assert asr.transcribe(tone(1.0)).text == "bonjour le monde"  # the non-Qwen stand-in path


def test_mlx_stt_leaves_text_alone_when_a_language_is_forced(build: Callable[..., Any]) -> None:
    asr = build("mlx_stt", model="fihriaLab/fihrIA-ASR-0.6B", model_language="Arabic")

    assert asr.transcribe(tone(1.0)).text == "language Darija bonjour le monde"


def test_mlx_stt_forwards_generate_kwargs(build: Callable[..., Any]) -> None:
    build("mlx_stt", generate_kwargs={"temperature": 0.0}).transcribe(tone(1.0))

    assert _calls("transcribe")[0]["temperature"] == 0.0


@pytest.mark.parametrize(
    ("model", "params", "expected"),
    [
        ("mlx-community/whisper-large-v3-turbo", {}, ["openai/whisper-large-v3-turbo"]),
        ("mlx-community/whisper-small-mlx", {}, ["openai/whisper-small"]),
        ("someone/whisper-custom", {}, ["openai/whisper-large-v3"]),
        ("mlx-community/whisper-small", {"processor_repo": "my/processor"}, ["my/processor"]),
        ("mlx-community/whisper-bundled", {}, []),
        ("mlx-community/parakeet-tdt-0.6b-v3", {}, []),
    ],
)
def test_mlx_stt_fetches_a_missing_whisper_processor(
    build: Callable[..., Any], model: str, params: dict[str, Any], expected: list[str]
) -> None:
    asr = build("mlx_stt", model=model, **params)

    assert [c["repo"] for c in _calls("processor")] == expected
    if expected:
        assert asr._model._processor == f"processor from {expected[0]}"


def test_paraformer_can_keep_spaces(build: Callable[..., Any]) -> None:
    assert build("paraformer", strip_spaces=False).transcribe(tone(1.0)).text == "你 好 世 界"


def test_qwen3_asr_forwards_only_languages_the_checkpoint_knows(
    build: Callable[..., Any],
) -> None:
    asr = build("qwen3_asr")
    known = asr.transcribe(tone(1.0), language="fr")
    unknown = asr.transcribe(tone(1.0), language="ary")
    detected = asr.transcribe(tone(1.0))

    assert [c["language"] for c in _calls("transcribe")] == ["fr", None, None]
    assert (known.language, unknown.language, detected.language) == ("fr", "ary", "fr")
    assert all(c["do_sample"] is False for c in _calls("generate"))


def test_qwen_asr_maps_iso_codes_to_language_names(build: Callable[..., Any]) -> None:
    asr = build("qwen_asr")
    asr.transcribe(tone(1.0), language="ar")
    asr.transcribe(tone(1.0), language="ary")

    assert [c["language"] for c in _calls("transcribe")] == ["Arabic", None]
    assert _calls("transcribe")[0]["rate"] == 16_000


def test_qwen_asr_auto_mode_never_forces_and_parses_the_prefix(
    build: Callable[..., Any],
) -> None:
    QWEN_RAW[0] = "language Darija<asr_text>التلفون ديالي طاح"
    out = build("qwen_asr", model="fihriaLab/fihrIA-ASR-0.6B", model_language="auto").transcribe(
        tone(1.0)
    )

    assert _calls("transcribe")[0]["language"] is None
    assert out.text == "التلفون ديالي طاح"
    assert out.language == "ary"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("language Darija<asr_text>سلام", ("Darija", "سلام")),
        ("language Darija سلام", ("Darija", "سلام")),
        (
            "language English<asr_text>language models are fun",
            ("English", "language models are fun"),
        ),
        ("  no prefix here ", (None, "no prefix here")),
        ("language Darija<asr_text>", ("Darija", "")),
    ],
)
def test_qwen_asr_split_language_prefix(
    build: Callable[..., Any], raw: str, expected: tuple[str | None, str]
) -> None:
    build("qwen_asr")
    module = importlib.import_module("s2st.backends.qwen_asr")

    assert module.split_language_prefix(raw) == expected
