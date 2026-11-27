"""TTS adapter glue, tested with each model library replaced by a stand-in.

Same technique as test_asr_adapters_stubbed.py: the stand-ins are installed in
sys.modules per test and removed afterwards, together with the adapter module
that was imported against them, so they never leak into the slow tests.

What this proves: blank text never reaches a model, the language mapping, the
conversion of whatever the library returns to mono float32, clipping without
rescaling, constructor parameters reaching the library, and HTTP error
handling (against a local fake server, never a real endpoint). What it cannot
prove: that the real library behaves like the stand-in.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

from s2st import registry
from s2st.types import Audio

CALLS: list[dict[str, Any]] = []
"""Every call an adapter makes into a stand-in library, in order."""

RAW = np.array([0.5, 1.5, -2.0, 0.25], dtype=np.float32)
"""What every stand-in model 'synthesizes'. Two samples are out of range on purpose."""
CLIPPED = np.array([0.5, 1.0, -1.0, 0.25], dtype=np.float32)


def _module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _record(fn: str, **kwargs: Any) -> None:
    CALLS.append({"fn": fn, **kwargs})


def _calls(fn: str) -> list[dict[str, Any]]:
    return [c for c in CALLS if c["fn"] == fn]


class FakeTensor:
    """Just enough of torch.Tensor for the adapters: detach/cpu/numpy and a dtype."""

    def __init__(self, array: Any) -> None:
        self.array = np.asarray(array)
        self.dtype = "torch.float32"

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def float(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.array

    def __getitem__(self, index: Any) -> FakeTensor:
        return FakeTensor(self.array[index])

    def squeeze(self, *args: Any) -> FakeTensor:
        return FakeTensor(np.squeeze(self.array, *args))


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
        no_grad=inference_mode,
        manual_seed=lambda seed: _record("seed", seed=seed),
        Tensor=FakeTensor,
    )


def _hf_hub() -> types.ModuleType:
    def hf_hub_download(repo: str, filename: str, revision: str | None = None, **kw: Any) -> str:
        _record("download", repo=repo, filename=filename, revision=revision)
        return f"/cache/{repo}/{revision or 'main'}/{filename}"

    return _module("huggingface_hub", hf_hub_download=hf_hub_download)


# --- stand-ins, one builder per backend: {module name: module} ---------------------------------


def _kokoro() -> dict[str, types.ModuleType]:
    class KModel:
        def __init__(self, repo_id: str, config: str, model: str) -> None:
            _record("load", repo=repo_id, config=config, weights=model)

        def to(self, device: str) -> KModel:
            _record("to", device=device)
            return self

        def eval(self) -> KModel:
            return self

    class KPipeline:
        def __init__(self, lang_code: str, repo_id: str, model: Any) -> None:
            _record("pipeline", lang_code=lang_code, repo=repo_id)
            self.lang_code = lang_code

        def __call__(self, text: str, voice: str, speed: float) -> Iterator[Any]:
            _record("synthesize", text=text, voice=voice, speed=speed, lang_code=self.lang_code)
            # Two chunks, the second as a (1, n) tensor: the adapter must join and flatten.
            yield types.SimpleNamespace(audio=FakeTensor(RAW[:2]))
            yield types.SimpleNamespace(audio=None)
            yield types.SimpleNamespace(audio=FakeTensor(RAW[2:][None, :]))

    return {
        "torch": _torch(),
        "huggingface_hub": _hf_hub(),
        "kokoro": _module("kokoro", KModel=KModel, KPipeline=KPipeline),
    }


def _kittentts() -> dict[str, types.ModuleType]:
    class Legacy:  # the inner ONNX model of a 0.8 checkpoint
        voice_aliases = {"Bruno": "expr-voice-3-m"}
        available_voices = ["expr-voice-3-m", "expr-voice-2-f"]

        def preprocessor(self, text: str) -> str:
            return text

        def _prepare_inputs(self, chunk: str, voice: str, speed: float) -> dict[str, Any]:
            return {"input_ids": np.zeros((1, 10 * len(chunk)))}  # 10 tokens per character

        def generate_single_chunk(self, chunk: str, voice: str, speed: float) -> np.ndarray:
            _record("synthesize", text=chunk, voice=voice, speed=speed)
            return RAW[None, :]

    class Tiny:
        languages = ["en", "fr", "de"]
        sample_rate = 24_000

        def generate(self, text: str, voice: str | None, language: str, speed: float) -> Any:
            _record("synthesize", text=text, voice=voice, language=language, speed=speed)
            return RAW

    class KittenTTS2:
        pass

    def load(model: str, backend: str) -> Any:
        _record("load", model=model, backend=backend)
        if model == "KittenML/kitten-tts-2":
            return KittenTTS2()
        if "kitten-tts-2-" in model:
            return Tiny()
        return types.SimpleNamespace(model=Legacy())

    return {
        "kittenml": _module("kittenml", KittenTTS=load),
        "kittenml.preprocess": _module("kittenml.preprocess", chunk_text=lambda text: [text]),
    }


def _pocket_tts() -> dict[str, types.ModuleType]:
    class Model:
        sample_rate = 24_000

        def to(self, device: str) -> Model:
            _record("to", device=device)
            return self

        def get_state_for_audio_prompt(self, voice: Any) -> str:
            _record("voice", voice=voice)
            return "state"

        def generate_audio(self, state: str, text: str, copy_state: bool) -> FakeTensor:
            _record("synthesize", state=state, text=text, copy_state=copy_state)
            return FakeTensor(RAW[None, :])  # [channels, samples]

    class TTSModel:
        @staticmethod
        def load_model(**kwargs: Any) -> Model:
            _record("load", **kwargs)
            return Model()

    return {"torch": _torch(), "pocket_tts": _module("pocket_tts", TTSModel=TTSModel)}


class _Ids:
    def __init__(self, n: int) -> None:
        self.n = n

    def numel(self) -> int:
        return self.n

    def to(self, device: str) -> _Ids:
        return self


def _mms_tts() -> dict[str, types.ModuleType]:
    class Tokenizer:
        def __init__(self, repo: str) -> None:
            self.is_uroman = "ara" in repo

        def __call__(self, text: str, return_tensors: str) -> Any:
            n = 0 if text.strip() == "???" else len(text)  # "???" is outside the vocabulary
            return types.SimpleNamespace(input_ids=_Ids(n), attention_mask=_Ids(n))

    class Model:
        config = types.SimpleNamespace(sampling_rate=16_000)
        speaking_rate = 1.0

        def to(self, device: str) -> Model:
            _record("to", device=device)
            return self

        def eval(self) -> Model:
            return self

        def __call__(self, input_ids: Any, attention_mask: Any, speaker_id: Any) -> Any:
            _record("synthesize", n=input_ids.n, speaker_id=speaker_id, rate=self.speaking_rate)
            return types.SimpleNamespace(waveform=FakeTensor(RAW[None, :]))

    def tokenizer(repo: str, revision: str | None = None) -> Tokenizer:
        _record("tokenizer", repo=repo, revision=revision)
        return Tokenizer(repo)

    def model(repo: str, revision: str | None = None) -> Model:
        _record("load", repo=repo, revision=revision)
        return Model()

    return {
        "torch": _torch(),
        "uroman": _module("uroman"),
        "transformers": _module(
            "transformers",
            AutoTokenizer=types.SimpleNamespace(from_pretrained=tokenizer),
            VitsModel=types.SimpleNamespace(from_pretrained=model),
        ),
    }


def _mlx_tts() -> dict[str, types.ModuleType]:
    class Model:
        sample_rate = 24_000

        def __init__(self, name: str) -> None:
            self.qwen = "Qwen3-TTS" in name
            self.supported_speakers = ["aiden", "vivian"] if self.qwen else []

        def get_supported_languages(self) -> list[str]:
            return ["auto", "english", "french"] if self.qwen else []

        def generate(self, text: str, **kwargs: Any) -> Iterator[Any]:
            _record("synthesize", text=text, **kwargs)
            yield types.SimpleNamespace(audio=RAW[:2])  # one result per segment
            yield types.SimpleNamespace(audio=RAW[2:])

    def load_model(name: str) -> Model:
        _record("load", model=name)
        return Model(name)

    random = types.SimpleNamespace(seed=lambda seed: _record("seed", seed=seed))
    return {
        "mlx": _module("mlx"),
        "mlx.core": _module("mlx.core", random=random, clear_cache=lambda: None),
        "mlx_audio": _module("mlx_audio"),
        "mlx_audio.tts": _module("mlx_audio.tts"),
        "mlx_audio.tts.utils": _module("mlx_audio.tts.utils", load_model=load_model),
    }


def _phonon() -> dict[str, types.ModuleType]:
    class TTS:
        sample_rate = 24_000

        def __init__(self, **kwargs: Any) -> None:
            _record("load", **kwargs)
            self.languages = ["fr"] if "-fr" in kwargs["model"] else ["en"]

        def synth(self, text: str, **kwargs: Any) -> np.ndarray:
            _record("synthesize", text=text, **kwargs)
            return RAW.astype(np.float64)

    return {"ptts": _module("ptts", TTS=TTS, set_num_threads=lambda n: _record("threads", n=n))}


def _chattts() -> dict[str, types.ModuleType]:
    class Params:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class Chat:
        InferCodeParams = Params
        RefineTextParams = Params

        def load(self, **kwargs: Any) -> bool:
            _record("load", **kwargs)
            return True

        def sample_random_speaker(self) -> str:
            _record("speaker")
            return "random-speaker"

        def infer(self, text: str, **kwargs: Any) -> list[np.ndarray]:
            _record("synthesize", text=text, **kwargs)
            return [RAW]

    def device(name: str) -> str:
        return f"device({name})"

    torch = _torch()
    torch.device = device
    return {
        "torch": torch,
        "huggingface_hub": _module(
            "huggingface_hub", constants=types.SimpleNamespace(HF_HUB_CACHE="/hf-cache")
        ),
        "ChatTTS": _module("ChatTTS", Chat=Chat),
    }


def _omnivoice() -> dict[str, types.ModuleType]:
    class Model:
        sampling_rate = 24_000

        def create_voice_clone_prompt(self, ref_audio: str, ref_text: str) -> str:
            _record("prompt", ref_audio=ref_audio, ref_text=ref_text)
            return f"prompt({ref_audio})"

        def generate(self, text: str, **kwargs: Any) -> list[np.ndarray]:
            _record("synthesize", text=text, **kwargs)
            return [RAW]

    class OmniVoice:
        @staticmethod
        def from_pretrained(model: str, device_map: str, dtype: Any) -> Model:
            _record("load", model=model, device=device_map, dtype=dtype)
            return Model()

    return {
        "torch": _torch(),
        "omnivoice": _module("omnivoice", OmniVoice=OmniVoice),
        "omnivoice.utils": _module("omnivoice.utils"),
        "omnivoice.utils.lang_map": _module(
            "omnivoice.utils.lang_map", LANG_IDS={"en", "fr", "ar", "ary"}
        ),
    }


def _irodori_tts() -> dict[str, types.ModuleType]:
    class Request:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class Runtime:
        codec = types.SimpleNamespace(sample_rate=48_000)

        @classmethod
        def from_key(cls, key: Any) -> Runtime:
            _record("load", key=key)
            return cls()

        def synthesize(self, req: Request) -> Any:
            _record("synthesize", **req.__dict__)
            return types.SimpleNamespace(audio=FakeTensor(RAW[None, :]), sample_rate=48_000)

    def download(repo: str) -> str:
        _record("download", repo=repo)
        return f"/cache/{repo}/model.safetensors"

    runtime = _module(
        "irodori_tts.inference_runtime",
        InferenceRuntime=Runtime,
        RuntimeKey=lambda **kw: kw,
        SamplingRequest=Request,
        default_runtime_device=lambda: "mps",
        download_hf_checkpoint=download,
    )
    return {"irodori_tts": _module("irodori_tts"), "irodori_tts.inference_runtime": runtime}


def _habibi() -> dict[str, types.ModuleType]:
    config = types.SimpleNamespace(
        model=types.SimpleNamespace(
            backbone="DiT", arch={"dim": 1}, mel_spec=types.SimpleNamespace(mel_spec_type="vocos")
        )
    )

    def load_model(cls: Any, arch: Any, ckpt: str, mel_spec_type: str, vocab_file: str,
                   device: str) -> str:  # fmt: skip
        _record("load", cls=cls, ckpt=ckpt, vocab=vocab_file, device=device)
        return "model"

    def preprocess(ref_audio: str, ref_text: str, show_info: Any) -> tuple[str, str]:
        _record("reference", ref_audio=ref_audio, ref_text=ref_text)
        return "/tmp/ref.wav", ref_text + ". "

    def infer_batch_process(ref_audio: Any, ref_text: str, batches: list[str], model: Any,
                            vocoder: Any, **kwargs: Any) -> Iterator[Any]:  # fmt: skip
        _record("synthesize", ref_text=ref_text, batches=batches, **kwargs)
        yield RAW[:2], 24_000
        yield RAW[2:], 24_000

    hf = _hf_hub()
    return {
        "torch": _torch(),
        "torchaudio": _module("torchaudio", load=lambda path: (np.zeros((1, 48_000)), 16_000)),
        "huggingface_hub": hf,
        "hydra": _module("hydra"),
        "hydra.utils": _module("hydra.utils", get_class=lambda name: f"class:{name}"),
        "omegaconf": _module(
            "omegaconf", OmegaConf=types.SimpleNamespace(load=lambda path: config)
        ),
        "f5_tts": _module("f5_tts", __file__=None, __path__=["/site/f5_tts"]),
        "f5_tts.infer": _module("f5_tts.infer"),
        "f5_tts.infer.utils_infer": _module(
            "f5_tts.infer.utils_infer",
            load_model=load_model,
            load_vocoder=lambda vocoder_name, device: "vocoder",
            preprocess_ref_audio_text=preprocess,
        ),
        "habibi_tts": _module("habibi_tts"),
        "habibi_tts.infer": _module("habibi_tts.infer"),
        "habibi_tts.infer.utils_infer": _module(
            "habibi_tts.infer.utils_infer",
            chunk_text=lambda text, max_chars: [text],
            infer_batch_process=infer_batch_process,
            device="mps",
        ),
        "habibi_tts.model": _module("habibi_tts.model"),
        "habibi_tts.model.utils": _module(
            "habibi_tts.model.utils",
            dialect_id_map={"UNK": "⓪", "MSA": "①", "EGY": "⑥", "MAR": "⑦", "TUN": "⑨"},
        ),
    }


STUBS: dict[str, Callable[[], dict[str, types.ModuleType]]] = {
    "kokoro": _kokoro,
    "kittentts": _kittentts,
    "pocket_tts": _pocket_tts,
    "mms_tts": _mms_tts,
    "mlx_tts": _mlx_tts,
    "phonon": _phonon,
    "chattts": _chattts,
    "omnivoice": _omnivoice,
    "irodori_tts": _irodori_tts,
    "habibi": _habibi,
}
# (a language the backend speaks, one it does not)
LANGUAGES: dict[str, tuple[str, str]] = {
    "kokoro": ("en", "de"),
    "kittentts": ("en", "fr"),
    "pocket_tts": ("en", "fr"),
    "mms_tts": ("en", "fr"),
    "mlx_tts": ("en", "de"),
    "phonon": ("en", "fr"),
    "chattts": ("zh", "fr"),
    "omnivoice": ("en", "xx"),
    "irodori_tts": ("ja", "en"),
    "habibi": ("ary", "ar"),
}
PARAMS: dict[str, dict[str, Any]] = {
    "habibi": {"reference_audio": "sample.wav", "reference_text": "التلفون ديالي طاح"},
}
"""Constructor params a backend cannot be built without (reference audio, URLs, ...)."""


@pytest.fixture
def build(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    """build(backend, **params) -> adapter instance, wired to stand-in libraries."""
    imported: list[str] = []

    def _build(backend: str, **params: Any) -> Any:
        for name, module in STUBS[backend]().items():
            monkeypatch.setitem(sys.modules, name, module)
        # Force a fresh import bound to the stand-ins, even if the real one was loaded.
        sys.modules.pop(f"s2st.backends.{backend}", None)
        registry._REGISTRY["tts"].pop(backend, None)
        imported.append(f"s2st.backends.{backend}")
        return registry.build("tts", backend, **{**PARAMS.get(backend, {}), **params})

    CALLS.clear()
    snapshot = {kind: dict(entries) for kind, entries in registry._REGISTRY.items()}
    monkeypatch.setattr(registry, "_REGISTRY", snapshot)
    yield _build
    for module in imported:
        sys.modules.pop(module, None)


# --- rules every adapter must follow -----------------------------------------------------------


@pytest.mark.parametrize("backend", sorted(STUBS))
class TestEveryAdapter:
    @pytest.mark.parametrize("text", ["", "   ", "\n\t "])
    def test_blank_text_never_reaches_the_model(
        self, build: Callable[..., Any], backend: str, text: str
    ) -> None:
        tts = build(backend)
        CALLS.clear()
        out = tts.synthesize(text, LANGUAGES[backend][0])

        assert isinstance(out, Audio)
        assert out.duration_s == 0
        assert out.sample_rate == tts.sample_rate
        assert not _calls("synthesize")

    def test_output_is_mono_float32_and_clipped_not_rescaled(
        self, build: Callable[..., Any], backend: str
    ) -> None:
        tts = build(backend)
        out = tts.synthesize("bonjour", LANGUAGES[backend][0])

        assert out.samples.dtype == np.float32 and out.samples.ndim == 1
        assert out.sample_rate == tts.sample_rate
        np.testing.assert_allclose(out.samples, CLIPPED, atol=1e-4)

    def test_unsupported_language_is_a_value_error_naming_the_backend(
        self, build: Callable[..., Any], backend: str
    ) -> None:
        tts = build(backend)
        CALLS.clear()
        with pytest.raises(ValueError, match=backend):
            tts.synthesize("bonjour", LANGUAGES[backend][1])
        assert not _calls("synthesize")


# --- shared helpers ------------------------------------------------------------------------------


def test_to_mono_float32_handles_int16_stereo_and_rejects_nan() -> None:
    from s2st.backends._tts import to_mono_float32

    pcm = np.array([[16384, -32768], [16384, -32768]], dtype=np.int16)  # 2 channels x 2 samples
    np.testing.assert_allclose(to_mono_float32("x", pcm), [0.5, -1.0])
    interleaved = np.array([[0.2, 0.4], [0.6, 0.8], [1.0, 1.2]], dtype=np.float64)  # (n, 2)
    np.testing.assert_allclose(to_mono_float32("x", interleaved), [0.3, 0.7, 1.0], atol=1e-6)
    with pytest.raises(RuntimeError, match="'x'.*non-finite"):
        to_mono_float32("x", np.array([0.1, np.nan]))


def test_map_language_drops_the_region_and_lists_supported_codes() -> None:
    from s2st.backends._tts import map_language

    assert map_language("x", "EN-us", {"en": 1}) == 1
    with pytest.raises(ValueError, match=r"'x'.*'ary'.*supported: en, fr"):
        map_language("x", "ary", {"fr": 1, "en": 2})


# --- behaviour specific to one adapter ---------------------------------------------------------


def test_kokoro_maps_languages_and_forwards_params(build: Callable[..., Any]) -> None:
    tts = build("kokoro", speed=1.2, english_variant="b", device="cpu")
    tts.synthesize("hello", "en")
    tts.synthesize("bonjour", "fr-FR")
    tts.synthesize("hola", "es")

    sent = _calls("synthesize")
    assert [c["lang_code"] for c in sent] == ["b", "f", "e"]
    assert [c["voice"] for c in sent] == ["bf_emma", "ff_siwis", "ef_dora"]
    assert {c["speed"] for c in sent} == {1.2}
    assert _calls("to")[0]["device"] == "cpu"
    assert len(_calls("load")) == 1  # one model shared by every language


def test_kokoro_pins_the_revision_for_weights_and_voices(build: Callable[..., Any]) -> None:
    tts = build("kokoro", revision="abc123", voice="af_bella,af_sky")
    tts.synthesize("hello", "en")

    assert {c["revision"] for c in _calls("download")} == {"abc123"}
    assert _calls("synthesize")[0]["voice"] == (
        "/cache/hexgrad/Kokoro-82M/abc123/voices/af_bella.pt,"
        "/cache/hexgrad/Kokoro-82M/abc123/voices/af_sky.pt"
    )


def test_kittentts_legacy_defaults_and_splits_chunks_over_the_token_limit(
    build: Callable[..., Any],
) -> None:
    tts = build("kittentts", speed=0.9)
    long_text = "word " * 20  # 100 chars -> 1000 tokens in the stand-in: split until <= 512
    out = tts.synthesize(long_text, "en")

    sent = _calls("synthesize")
    assert all(10 * len(c["text"]) <= 512 for c in sent) and len(sent) > 1
    assert " ".join(c["text"] for c in sent).split() == long_text.split()
    assert {(c["voice"], c["speed"]) for c in sent} == {("Bruno", 0.9)}
    assert len(out.samples) == len(sent) * len(RAW)
    assert _calls("load")[0]["backend"] == "cpu"


def test_kittentts_legacy_rejects_an_unknown_voice(build: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match="voice 'Nobody'"):
        build("kittentts", voice="Nobody")


def test_kittentts_2_tiny_maps_languages_and_forwards_the_voice(build: Callable[..., Any]) -> None:
    tts = build("kittentts", model="KittenML/kitten-tts-2-mini", voice="camille")
    tts.synthesize("bonjour", "fr-FR")

    assert _calls("synthesize")[0] == {
        "fn": "synthesize",
        "text": "bonjour",
        "voice": "camille",
        "language": "fr",
        "speed": 1.0,
    }
    with pytest.raises(ValueError, match="kittentts.*supported: de, en, fr"):
        tts.synthesize("hola", "es")


def test_kittentts_rejects_the_kittentts_2_language_model(build: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match="language model"):
        build("kittentts", model="KittenML/kitten-tts-2")


def test_pocket_tts_loads_the_language_config_and_speaks_only_that_language(
    build: Callable[..., Any],
) -> None:
    tts = build("pocket_tts", language="fr-FR", voice="fantine", temperature=0.5, device="mps")
    tts.synthesize("bonjour", "fr")

    assert _calls("load")[0] == {
        "fn": "load",
        "language": "french",
        "temp": 0.5,
        "eos_threshold": None,
        "quantize": False,
    }
    assert _calls("voice")[0]["voice"] == "fantine"
    assert _calls("to")[0]["device"] == "mps"
    assert _calls("synthesize")[0]["copy_state"] is True
    with pytest.raises(ValueError, match="pocket_tts.*supported: fr"):
        tts.synthesize("hello", "en")


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ("french_24l", {"language": "french_24l"}),
        ("hf://me/repo/model.yaml@v1", {"config": "hf://me/repo/model.yaml@v1"}),
        ("./custom.yaml", {"config": "./custom.yaml"}),
    ],
)
def test_pocket_tts_config_variants(
    build: Callable[..., Any], config: str, expected: dict[str, str]
) -> None:
    build("pocket_tts", language="fr", config=config)

    load = _calls("load")[0]
    assert {k: load[k] for k in expected} == expected
    assert not ({"language", "config"} - set(expected)) & set(load)


def test_pocket_tts_reseeds_before_every_call(build: Callable[..., Any]) -> None:
    tts = build("pocket_tts", seed=7)
    tts.synthesize("one", "en")
    tts.synthesize("two", "en")

    assert [c["seed"] for c in _calls("seed")] == [7, 7]
    assert [c["fn"] for c in CALLS if c["fn"] in ("seed", "synthesize")] == [
        "seed",
        "synthesize",
        "seed",
        "synthesize",
    ]


def test_pocket_tts_rejects_an_unsupported_constructor_language(build: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match="pocket_tts.*'ja'"):
        build("pocket_tts", language="ja")


@pytest.mark.parametrize(
    ("language", "repo", "accepted"),
    [
        ("en", "facebook/mms-tts-eng", ["en", "eng", "EN-us"]),
        ("fra", "facebook/mms-tts-fra", ["fra"]),
        ("ar", "facebook/mms-tts-ara", ["ar", "ara"]),
        ("tgl", "facebook/mms-tts-tgl", ["tgl"]),
    ],
)
def test_mms_tts_picks_the_checkpoint_from_the_language(
    build: Callable[..., Any], language: str, repo: str, accepted: list[str]
) -> None:
    tts = build("mms_tts", language=language, revision="r1", device="cpu")
    for code in accepted:
        tts.synthesize("salut", code)

    assert _calls("load")[0] == {"fn": "load", "repo": repo, "revision": "r1"}
    assert _calls("tokenizer")[0]["revision"] == "r1"
    assert len(_calls("synthesize")) == len(accepted)


def test_mms_tts_rejects_an_unknown_two_letter_code(build: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match="mms_tts.*'zz'"):
        build("mms_tts", language="zz")


def test_mms_tts_forwards_voice_params_and_reseeds(build: Callable[..., Any]) -> None:
    tts = build("mms_tts", model="me/vits", speaking_rate=1.3, speaker_id=2, seed=5)
    tts.synthesize("hello", "en")

    assert _calls("load")[0]["repo"] == "me/vits"
    assert _calls("synthesize")[0] == {"fn": "synthesize", "n": 5, "speaker_id": 2, "rate": 1.3}
    assert _calls("seed")[0]["seed"] == 5


def test_mms_tts_text_with_no_known_characters_is_empty_audio(build: Callable[..., Any]) -> None:
    tts = build("mms_tts")
    assert tts.synthesize("???", "en").duration_s == 0
    assert not _calls("synthesize")


def test_mms_tts_needs_uroman_for_non_latin_checkpoints(
    build: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    without_uroman = {k: v for k, v in _mms_tts().items() if k != "uroman"}
    monkeypatch.setitem(STUBS, "mms_tts", lambda: without_uroman)
    monkeypatch.setitem(sys.modules, "uroman", None)  # import uroman -> ImportError
    with pytest.raises(ImportError):
        build("mms_tts", language="ar")


def test_mlx_tts_maps_iso_codes_to_the_languages_the_model_reports(
    build: Callable[..., Any],
) -> None:
    tts = build("mlx_tts", voice="Vivian", temperature=0.7, instruct="calm", seed=3)
    tts.synthesize("hello", "en")
    tts.synthesize("bonjour", "fr")

    first, second = _calls("synthesize")
    assert (first["lang_code"], second["lang_code"]) == ("english", "french")
    assert first == {
        "fn": "synthesize",
        "text": "hello",
        "lang_code": "english",
        "voice": "Vivian",
        "instruct": "calm",
        "speed": 1.0,
        "temperature": 0.7,
    }  # None-valued options are not sent, so the model's own defaults apply
    assert [c["seed"] for c in _calls("seed")] == [3, 3]


def test_mlx_tts_explicit_languages_for_models_that_do_not_report_them(
    build: Callable[..., Any],
) -> None:
    with pytest.raises(ValueError, match="does not report its languages"):
        build("mlx_tts", model="mlx-community/Kokoro-82M-bf16", voice="af_heart")
    tts = build(
        "mlx_tts", model="mlx-community/Kokoro-82M-bf16", voice="af_heart", languages={"en": "a"}
    )
    tts.synthesize("hello", "en")

    assert _calls("synthesize")[0]["lang_code"] == "a"


def test_mlx_tts_rejects_an_unknown_speaker(build: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match="unknown voice 'nobody'.*aiden, vivian"):
        build("mlx_tts", voice="nobody")


def test_mlx_tts_forwards_reference_audio_and_extra_kwargs(build: Callable[..., Any]) -> None:
    tts = build(
        "mlx_tts",
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        voice=None,
        reference_audio="ref.wav",
        reference_text="hi there",
        generate_kwargs={"top_k": 20},
    )
    tts.synthesize("hello", "en")

    call = _calls("synthesize")[0]
    assert (call["ref_audio"], call["ref_text"], call["top_k"]) == ("ref.wav", "hi there", 20)
    assert "voice" not in call


def test_phonon_forwards_params_and_passes_the_seed_on_every_call(
    build: Callable[..., Any],
) -> None:
    tts = build(
        "phonon",
        revision="abc",
        voice="Zoey",
        temperature=0.5,
        seed=9,
        device="metal",
        num_threads=4,
    )
    tts.synthesize("hello", "en")

    load = _calls("load")[0]
    assert load["model"] == "hf://gradium/phonon-31m-en@abc"
    assert (load["lang"], load["device"], load["voice"], load["seed"]) == ("en", "metal", "Zoey", 9)
    assert _calls("threads")[0]["n"] == 4
    assert _calls("synthesize")[0] == {
        "fn": "synthesize",
        "text": "hello",
        "voice": "Zoey",
        "temperature": 0.5,
        "seed": 9,
    }


@pytest.mark.parametrize(
    ("model", "revision", "expected"),
    [
        ("gradium/phonon-31m-en", None, "hf://gradium/phonon-31m-en"),
        ("hf://gradium/phonon-31m-en@v1", "ignored", "hf://gradium/phonon-31m-en@v1"),
        ("./local/phonon", "ignored", "./local/phonon"),
    ],
)
def test_phonon_hub_path(
    build: Callable[..., Any], model: str, revision: str | None, expected: str
) -> None:
    build("phonon")  # imports the module against the stand-in, cleaned up by the fixture

    assert sys.modules["s2st.backends.phonon"].hub_path(model, revision) == expected


def test_phonon_rejects_a_language_the_checkpoint_was_not_trained_on(
    build: Callable[..., Any],
) -> None:
    with pytest.raises(ValueError, match="trained on fr, not 'en'"):
        build("phonon", model="gradium/phonon-40m-fr", language="en")
    tts = build("phonon", model="gradium/phonon-40m-fr", language="fr")
    with pytest.raises(ValueError, match="phonon.*supported: fr"):
        tts.synthesize("hello", "en")


def test_chattts_loads_from_the_hf_cache_and_draws_the_speaker_from_the_seed(
    build: Callable[..., Any],
) -> None:
    build("chattts", seed=11, device="mps")

    load = _calls("load")[0]
    assert (load["source"], load["custom_path"], load["device"]) == (
        "huggingface",
        "/hf-cache",
        "device(mps)",
    )
    assert [c["fn"] for c in CALLS if c["fn"] in ("seed", "speaker")] == ["seed", "speaker"]
    assert _calls("seed")[0]["seed"] == 11


def test_chattts_builds_fresh_seeded_params_per_call_and_skips_refinement(
    build: Callable[..., Any],
) -> None:
    tts = build("chattts", speaker="spk", seed=4, temperature=0.2)
    tts.synthesize("hello", "en")
    tts.synthesize("你好", "zh")

    first, second = _calls("synthesize")
    assert not _calls("speaker")  # a given speaker is not re-drawn
    assert (first["lang"], second["lang"]) == ("en", "zh")
    assert first["skip_refine_text"] is True
    code = first["params_infer_code"]
    assert (code.spk_emb, code.manual_seed, code.temperature) == ("spk", 4, 0.2)
    assert first["params_refine_text"].manual_seed == 4
    assert first["params_infer_code"] is not second["params_infer_code"]


def test_omnivoice_passes_ary_through_and_rejects_unknown_ids(build: Callable[..., Any]) -> None:
    tts = build("omnivoice", device="mps", seed=2)
    tts.synthesize("سلام", "ary")
    tts.synthesize("hello", "en-GB")

    assert [c["language"] for c in _calls("synthesize")] == ["ary", "en"]
    assert [c["seed"] for c in _calls("seed")] == [2, 2]
    assert _calls("load")[0] == {
        "fn": "load",
        "model": "k2-fsa/OmniVoice",
        "device": "mps",
        "dtype": "float16",
    }
    # OmniVoice itself would fall back to language-agnostic mode with a warning.
    with pytest.raises(ValueError, match=r"omnivoice.*'xx'.*supported \(4\): ar, ary, en, fr"):
        tts.synthesize("hello", "xx")


def test_omnivoice_encodes_the_reference_once_and_reuses_it(build: Callable[..., Any]) -> None:
    tts = build(
        "omnivoice", reference_audio="sample.wav", reference_text="التلفون ديالي طاح", device="cpu"
    )
    tts.synthesize("سلام", "ary")
    tts.synthesize("بسلامة", "ary")

    assert _calls("prompt") == [
        {"fn": "prompt", "ref_audio": "sample.wav", "ref_text": "التلفون ديالي طاح"}
    ]
    assert {c["voice_clone_prompt"] for c in _calls("synthesize")} == {"prompt(sample.wav)"}
    assert _calls("load")[0]["dtype"] == "float32"  # cpu


@pytest.mark.parametrize(
    "params",
    [
        {"reference_audio": "sample.wav"},
        {"reference_text": "only text"},
        {"reference_audio": "a.wav", "reference_text": "t", "instruct": "female"},
    ],
)
def test_omnivoice_rejects_incomplete_or_conflicting_voice_params(
    build: Callable[..., Any], params: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match="omnivoice"):
        build("omnivoice", **params)
    assert not _calls("load")


def test_omnivoice_forwards_decoding_and_design_params(build: Callable[..., Any]) -> None:
    tts = build("omnivoice", instruct="female, low pitch", num_step=16, speed=1.1)
    tts.synthesize("hello", "en")

    call = _calls("synthesize")[0]
    assert (call["instruct"], call["num_step"], call["speed"]) == ("female, low pitch", 16, 1.1)
    assert "voice_clone_prompt" not in call


def test_irodori_tts_forwards_voice_params_and_the_seed(
    build: Callable[..., Any], tmp_path: Any
) -> None:
    clip = tmp_path / "ref.wav"
    clip.write_bytes(b"RIFF")
    tts = build(
        "irodori_tts", caption="落ち着いた声", reference_audio=str(clip), seed=3, num_steps=8
    )
    tts.synthesize("こんにちは", "ja")

    key = _calls("load")[0]["key"]
    assert key["checkpoint"] == "/cache/Aratako/Irodori-TTS-v4.1-Small-MF/model.safetensors"
    assert (key["model_device"], key["codec_device"]) == ("mps", "mps")  # "auto"
    req = _calls("synthesize")[0]
    assert (req["caption"], req["ref_wav"], req["no_ref"]) == ("落ち着いた声", str(clip), False)
    assert (req["seed"], req["num_steps"], req["text"]) == (3, 8, "こんにちは")
    assert tts.sample_rate == 48_000


def test_irodori_tts_without_a_reference_sets_no_ref(build: Callable[..., Any]) -> None:
    build("irodori_tts", device="cpu").synthesize("こんにちは", "ja")

    assert _calls("synthesize")[0]["no_ref"] is True
    assert _calls("load")[0]["key"]["model_device"] == "cpu"


def test_irodori_tts_rejects_a_missing_reference_file(build: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match="reference audio not found"):
        build("irodori_tts", reference_audio="/nope.wav")


def test_habibi_defaults_to_the_specialized_mar_checkpoint(build: Callable[..., Any]) -> None:
    tts = build("habibi", revision="r2", seed=6, nfe_step=16)
    tts.synthesize("سلام", "ary")

    downloads = [(c["filename"], c["revision"]) for c in _calls("download")]
    assert downloads == [
        ("Specialized/MAR/model_100000.safetensors", "r2"),
        ("Specialized/MAR/vocab.txt", "r2"),
    ]
    assert _calls("load")[0]["device"] == "mps"  # habibi's own "auto"
    assert _calls("reference")[0] == {
        "fn": "reference",
        "ref_audio": "sample.wav",
        "ref_text": "التلفون ديالي طاح",
    }
    call = _calls("synthesize")[0]
    assert call["dialect_id"] is None  # a Specialized model gets no dialect token
    assert (call["streaming"], call["nfe_step"], call["batches"]) == (True, 16, ["سلام"])
    assert _calls("seed")[0]["seed"] == 6


def test_habibi_unified_checkpoint_wraps_the_dialect_id(build: Callable[..., Any]) -> None:
    tts = build("habibi", checkpoint="Unified", dialect="mar")
    tts.synthesize("سلام", "ary")

    assert [c["filename"] for c in _calls("download")] == [
        "Unified/model_200000.safetensors",
        "Unified/vocab.txt",
    ]
    assert _calls("synthesize")[0]["dialect_id"] == "⑦"


@pytest.mark.parametrize(
    ("dialect", "accepted", "rejected"),
    [("MAR", "ary", "arz"), ("EGY", "arz", "ary"), ("MSA", "ar", "ary")],
)
def test_habibi_accepts_only_the_iso_code_of_its_dialect(
    build: Callable[..., Any], dialect: str, accepted: str, rejected: str
) -> None:
    tts = build("habibi", dialect=dialect)
    tts.synthesize("سلام", accepted)
    with pytest.raises(ValueError, match="habibi"):
        tts.synthesize("سلام", rejected)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"dialect": "TUN"}, "no Specialized checkpoint for 'TUN'"),
        ({"dialect": "XYZ"}, "unknown dialect 'XYZ'"),
        ({"checkpoint": "Big"}, "must be 'Specialized' or 'Unified'"),
        ({"reference_text": "  "}, "reference_text is required"),
    ],
)
def test_habibi_rejects_bad_params_before_loading(
    build: Callable[..., Any], params: dict[str, str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build("habibi", **params)
    assert not _calls("load")


def test_habibi_unified_covers_dialects_without_a_specialized_model(
    build: Callable[..., Any],
) -> None:
    tts = build("habibi", checkpoint="Unified", dialect="TUN")
    tts.synthesize("سلام", "aeb")

    assert _calls("synthesize")[0]["dialect_id"] == "⑨"


# --- HTTP clients, against a local fake server ------------------------------------------------


class FakeSpeechServer:
    """A local HTTP server. Records each request; answers with whatever `reply` holds."""

    def __init__(self) -> None:
        import http.server
        import json
        import threading

        self.requests: list[dict[str, Any]] = []
        self.reply: tuple[int, str, bytes] = (200, "audio/pcm", b"")
        self.delay_s = 0.0
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                server.requests.append(
                    {
                        "path": self.path,
                        "headers": dict(self.headers),
                        "json": json.loads(self.rfile.read(length) or b"{}"),
                    }
                )
                if server.delay_s:
                    import time

                    time.sleep(server.delay_s)
                status, content_type, body = server.reply
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _wav(samples: np.ndarray, rate: int, subtype: str = "FLOAT") -> bytes:
    import io

    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype=subtype)
    return buffer.getvalue()


def _pcm(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


def _minimax_body(audio: bytes, code: int = 0, msg: str = "success") -> bytes:
    import json

    return json.dumps(
        {
            "data": {"audio": audio.hex(), "status": 2} if code == 0 else None,
            "extra_info": {"audio_sample_rate": 32000, "audio_format": "wav"},
            "base_resp": {"status_code": code, "status_msg": msg},
        }
    ).encode()


@pytest.fixture
def server() -> Iterator[FakeSpeechServer]:
    fake = FakeSpeechServer()
    yield fake
    fake.close()


@pytest.fixture
def http_build(server: FakeSpeechServer, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """http_build(backend, **params) -> a client pointed at the fake server, keys set."""
    monkeypatch.setenv("TEST_TTS_KEY", "sk-secret-123")
    monkeypatch.setenv("MINIMAX_API_KEY", "mm-secret-456")
    monkeypatch.delenv("DRAMA3_API_KEY", raising=False)

    def _build(backend: str, **params: Any) -> Any:
        base = server.url if backend == "minimax" else f"{server.url}/v1"
        return registry.build("tts", backend, **{"base_url": base, **params})

    return _build


def _ok_reply(backend: str, samples: np.ndarray) -> tuple[int, str, bytes]:
    if backend == "minimax":
        return 200, "application/json", _minimax_body(_wav(samples, 32_000))
    if backend == "openai_speech":
        return 200, "audio/wav", _wav(samples, 24_000)  # used with response_format: wav below
    return 200, "audio/pcm", _pcm(samples)


HTTP_PARAMS = {
    "openai_speech": {"response_format": "wav", "api_key_env": "TEST_TTS_KEY"},
    "drama3": {},
    "minimax": {},
}
HTTP_LANGUAGES = {"openai_speech": ("en", None), "drama3": ("en", None), "minimax": ("en", "ary")}


@pytest.mark.parametrize("backend", sorted(HTTP_PARAMS))
class TestEveryHTTPClient:
    @pytest.mark.parametrize("text", ["", "  \n"])
    def test_blank_text_sends_no_request(
        self, http_build: Callable[..., Any], server: FakeSpeechServer, backend: str, text: str
    ) -> None:
        tts = http_build(backend, **HTTP_PARAMS[backend])
        out = tts.synthesize(text, HTTP_LANGUAGES[backend][0])

        assert out.duration_s == 0 and out.sample_rate == tts.sample_rate
        assert server.requests == []

    def test_decodes_downmixes_and_clips(
        self, http_build: Callable[..., Any], server: FakeSpeechServer, backend: str
    ) -> None:
        tts = http_build(backend, **HTTP_PARAMS[backend])
        stereo = np.stack([RAW, RAW], axis=1)  # (n, 2), identical channels
        server.reply = _ok_reply(backend, RAW if backend == "drama3" else stereo)
        out = tts.synthesize("hello", HTTP_LANGUAGES[backend][0])

        assert out.samples.dtype == np.float32 and out.samples.ndim == 1
        assert out.sample_rate == tts.sample_rate
        np.testing.assert_allclose(out.samples, CLIPPED, atol=1e-4)
        assert server.requests[0]["json"].get("input", server.requests[0]["json"].get("text")) == (
            "hello"
        )

    def test_http_error_is_a_runtime_error_with_status_and_backend(
        self, http_build: Callable[..., Any], server: FakeSpeechServer, backend: str
    ) -> None:
        tts = http_build(backend, **HTTP_PARAMS[backend])
        key = {"openai_speech": "sk-secret-123", "minimax": "mm-secret-456"}.get(backend, "")
        server.reply = (429, "application/json", f'{{"error": "slow down {key}"}}'.encode())

        with pytest.raises(RuntimeError, match=rf"{backend}.*HTTP 429") as info:
            tts.synthesize("hello", HTTP_LANGUAGES[backend][0])
        if key:
            assert key not in str(info.value)  # a key the server echoes back is scrubbed

    def test_unreachable_server_is_a_runtime_error(
        self, http_build: Callable[..., Any], backend: str
    ) -> None:
        tts = http_build(backend, base_url="http://127.0.0.1:9", **HTTP_PARAMS[backend])
        with pytest.raises(RuntimeError, match=rf"{backend}.*no response"):
            tts.synthesize("hello", HTTP_LANGUAGES[backend][0])

    def test_timeout_is_enforced(
        self, http_build: Callable[..., Any], server: FakeSpeechServer, backend: str
    ) -> None:
        tts = http_build(backend, timeout=0.2, **HTTP_PARAMS[backend])
        server.delay_s = 0.5
        with pytest.raises(RuntimeError, match=rf"{backend}.*no response"):
            tts.synthesize("hello", HTTP_LANGUAGES[backend][0])

    def test_unsupported_language_sends_no_request(
        self, http_build: Callable[..., Any], server: FakeSpeechServer, backend: str
    ) -> None:
        bad = HTTP_LANGUAGES[backend][1]
        if bad is None:
            pytest.skip(f"{backend} accepts any language unless `languages` is configured")
        tts = http_build(backend, **HTTP_PARAMS[backend])
        with pytest.raises(ValueError, match=backend):
            tts.synthesize("hello", bad)
        assert server.requests == []


def test_openai_speech_request_shape_and_key_from_the_named_variable(
    http_build: Callable[..., Any], server: FakeSpeechServer
) -> None:
    tts = http_build(
        "openai_speech", model="tts-1", voice="nova", speed=1.2, instructions="calm",
        api_key_env="TEST_TTS_KEY", extra_body={"task_type": "CustomVoice"},
    )  # fmt: skip
    server.reply = (200, "audio/pcm", _pcm(np.array([0.5, -0.5])))
    out = tts.synthesize("hello", "fr")

    request = server.requests[0]
    assert request["path"] == "/v1/audio/speech"
    assert request["headers"]["Authorization"] == "Bearer sk-secret-123"
    assert request["json"] == {
        "model": "tts-1", "response_format": "pcm", "voice": "nova", "speed": 1.2,
        "instructions": "calm", "task_type": "CustomVoice", "input": "hello",
    }  # fmt: skip
    np.testing.assert_allclose(out.samples, [0.5, -0.5], atol=1e-4)
    assert out.sample_rate == 24_000


def test_openai_speech_unset_key_sends_no_authorization(
    http_build: Callable[..., Any], server: FakeSpeechServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UNSET_KEY_VAR", raising=False)
    tts = http_build("openai_speech", api_key_env="UNSET_KEY_VAR")
    server.reply = (200, "audio/pcm", _pcm(np.array([0.1])))
    tts.synthesize("hello", "en")

    assert "Authorization" not in server.requests[0]["headers"]


def test_openai_speech_languages_mapping_restricts_and_sends_the_field(
    http_build: Callable[..., Any], server: FakeSpeechServer
) -> None:
    tts = http_build(
        "openai_speech", languages={"en": "English", "fr": "French"}, language_field="language"
    )
    server.reply = (200, "audio/pcm", _pcm(np.array([0.1])))
    tts.synthesize("bonjour", "fr")

    assert server.requests[0]["json"]["language"] == "French"
    with pytest.raises(ValueError, match="openai_speech.*supported: en, fr"):
        tts.synthesize("hola", "es")


def test_openai_speech_rejects_a_wav_at_another_rate(
    http_build: Callable[..., Any], server: FakeSpeechServer
) -> None:
    tts = http_build("openai_speech", response_format="wav", sample_rate=24_000)
    server.reply = (200, "audio/wav", _wav(RAW, 22_050))

    with pytest.raises(RuntimeError, match="22050 Hz.*24000 Hz"):
        tts.synthesize("hello", "en")


def test_drama3_sends_the_reference_as_base64_and_never_the_openai_key(
    http_build: Callable[..., Any],
    server: FakeSpeechServer,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    import base64

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-should-not-leak")
    clip = tmp_path / "ref.wav"
    clip.write_bytes(b"RIFF-fake-wav")
    tts = http_build("drama3", reference_audio=str(clip), reference_text="hi there", seed=5)
    server.reply = (200, "audio/pcm", _pcm(np.array([0.1, 0.2])))
    tts.synthesize("hello", "ja")

    request = server.requests[0]
    assert "Authorization" not in request["headers"]
    body = request["json"]
    assert body["references"] == [
        {"data": base64.b64encode(b"RIFF-fake-wav").decode(), "text": "hi there"}
    ]
    assert (body["model"], body["response_format"], body["stream"]) == (
        "fishaudio/drama-3",
        "pcm",
        True,
    )
    assert (body["top_k"], body["seed"]) == (4097, 5)
    assert "voice" not in body
    assert tts.sample_rate == 44_100


def test_drama3_needs_both_reference_params(http_build: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match="drama3"):
        http_build("drama3", reference_text="only text")


def test_minimax_request_shape(http_build: Callable[..., Any], server: FakeSpeechServer) -> None:
    tts = http_build("minimax", voice="Arabic_Man", speed=1.1, pitch=-2, sample_rate=24_000)
    server.reply = (200, "application/json", _minimax_body(_wav(RAW, 24_000)))
    tts.synthesize("مرحبا", "ar")

    request = server.requests[0]
    assert request["path"] == "/v1/t2a_v2"
    assert request["headers"]["Authorization"] == "Bearer mm-secret-456"
    body = request["json"]
    assert (body["text"], body["stream"], body["language_boost"]) == ("مرحبا", False, "Arabic")
    assert body["voice_setting"] == {
        "voice_id": "Arabic_Man",
        "speed": 1.1,
        "vol": 1.0,
        "pitch": -2,
    }
    assert body["audio_setting"] == {"sample_rate": 24_000, "format": "wav", "channel": 1}


def test_minimax_api_error_in_a_200_response(
    http_build: Callable[..., Any], server: FakeSpeechServer
) -> None:
    tts = http_build("minimax")
    server.reply = (200, "application/json", _minimax_body(b"", code=1004, msg="auth failed"))

    with pytest.raises(RuntimeError, match="minimax.*API error 1004: auth failed"):
        tts.synthesize("hello", "en")


def test_minimax_requires_its_key_at_construction(
    http_build: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MINIMAX_API_KEY")
    with pytest.raises(ValueError, match="MINIMAX_API_KEY is not set"):
        http_build("minimax")


@pytest.mark.parametrize(
    "params", [{"speed": 3.0}, {"vol": 0}, {"pitch": 13}, {"sample_rate": 48_000}]
)
def test_minimax_rejects_out_of_range_settings(
    http_build: Callable[..., Any], params: dict[str, float]
) -> None:
    with pytest.raises(ValueError, match="minimax"):
        http_build("minimax", **params)
