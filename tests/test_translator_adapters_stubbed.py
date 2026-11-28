"""Translator adapter glue, tested with each model library replaced by a stand-in.

Same technique as test_asr_adapters_stubbed.py: the stand-ins are installed in
sys.modules per test and removed afterwards, together with the adapter module
that was imported against them, so they never leak into the slow tests.

What this proves: blank text never reaches a model, the language code
mapping, unsupported pairs, greedy decoding, the token budget, the prompt each
LLM backend builds, every output-cleaning rule, and pivot routing. What it
cannot prove: that the real library behaves like the stand-in.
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
from s2st.backends._mt import clean_llm_output, token_budget
from s2st.types import Translation

CALLS: list[dict[str, Any]] = []
"""Every call an adapter makes into a stand-in library, in order."""

REPLY = [" model output "]
"""What every stand-in model decodes to. Tests may replace [0]."""


def _module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _record(fn: str, **kwargs: Any) -> None:
    CALLS.append({"fn": fn, **kwargs})


def _calls(fn: str) -> list[dict[str, Any]]:
    return [c for c in CALLS if c["fn"] == fn]


class FakeIds:
    """Just enough of a torch tensor of token ids: shape, indexing, len, .to()."""

    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    @property
    def shape(self) -> tuple[int, ...]:
        return self.array.shape

    def to(self, *args: Any, **kwargs: Any) -> FakeIds:
        return self

    def __getitem__(self, index: Any) -> FakeIds:
        return FakeIds(self.array[index])

    def __len__(self) -> int:
        return len(self.array)


def ids(n: int) -> FakeIds:
    """A (1, n) batch of token ids."""
    return FakeIds(np.zeros((1, n), dtype=np.int64))


class Inputs(dict):
    def to(self, *args: Any, **kwargs: Any) -> Inputs:
        _record("inputs_to", args=args, kwargs=kwargs)
        return self


def _n_tokens(text: str) -> int:
    return len(text.split())


def _torch() -> types.ModuleType:
    @contextmanager
    def inference_mode() -> Iterator[None]:
        yield

    return _module(
        "torch",
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        inference_mode=inference_mode,
        no_grad=inference_mode,
    )


class _Model:
    """A stand-in for any Transformers model: generate() returns prompt + 5 new ids."""

    def __init__(self, repo: str, **kwargs: Any) -> None:
        _record("load_model", repo=repo, **kwargs)

    def to(self, device: str) -> _Model:
        _record("to", device=device)
        return self

    def eval(self) -> _Model:
        return self

    def generate(self, **kwargs: Any) -> FakeIds:
        _record("generate", **kwargs)
        return ids(kwargs["input_ids"].shape[-1] + 5)


def _auto_model(cls_name: str) -> Any:
    return types.SimpleNamespace(
        from_pretrained=lambda repo, revision=None, **kw: _Model(repo, revision=revision, **kw)
    )


# --- stand-ins, one builder per backend: {module name: module} ---------------------------------

NLLB_KNOWN = ["eng_Latn", "fra_Latn", "jpn_Jpan", "ary_Arab", "arb_Arab", "zho_Hans", "zho_Hant"]


def _nllb() -> dict[str, types.ModuleType]:
    class Tokenizer:
        unk_token_id = 3
        additional_special_tokens = NLLB_KNOWN

        def __init__(self) -> None:
            self.src_lang = "eng_Latn"

        def get_vocab(self) -> dict[str, int]:
            return {t: i + 10 for i, t in enumerate(NLLB_KNOWN)}

        def convert_tokens_to_ids(self, token: str) -> int:
            return self.get_vocab().get(token, self.unk_token_id)

        def __call__(self, text: str, return_tensors: str) -> dict[str, Any]:
            _record("tokenize", text=text, src_lang=self.src_lang)
            return {"input_ids": ids(_n_tokens(text) + 2)}

        def batch_decode(self, ids: Any, skip_special_tokens: bool) -> list[str]:
            _record("decode", skip_special_tokens=skip_special_tokens)
            return [REPLY[0]]

    tokenizer = types.SimpleNamespace(from_pretrained=lambda repo, revision=None: Tokenizer())
    return {
        "torch": _torch(),
        "transformers": _module(
            "transformers",
            AutoTokenizer=tokenizer,
            AutoModelForSeq2SeqLM=_auto_model("seq2seq"),
        ),
    }


class _ChatTokenizer:
    """apply_chat_template counts the words of the user message, plus 10 for the template."""

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> Inputs:
        _record("chat_template", messages=messages, **kwargs)
        content = messages[0]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        return Inputs(input_ids=ids(_n_tokens(text) + 10))

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, Any]:
        _record("tokenize", text=text, add_special_tokens=add_special_tokens)
        return {"input_ids": list(range(_n_tokens(text)))}

    def decode(self, token_ids: FakeIds, skip_special_tokens: bool) -> str:
        _record("decode", n_ids=len(token_ids), skip_special_tokens=skip_special_tokens)
        return REPLY[0]


def _prompted_lm() -> dict[str, types.ModuleType]:
    tokenizer = types.SimpleNamespace(from_pretrained=lambda repo, revision=None: _ChatTokenizer())
    return {
        "torch": _torch(),
        "transformers": _module(
            "transformers", AutoTokenizer=tokenizer, AutoModelForCausalLM=_auto_model("causal")
        ),
    }


GEMMA_TEMPLATE = """{%- set languages = {
    "ar": "Arabic",
    "ar-MA": "Arabic",
    "en": "English",
    "en-GB": "English",
    "fr": "French",
    "ja": "Japanese",
    "zh-TW": "Chinese",
    "zh": "Chinese",
}
-%}
{{ bos_token }}{%- if x -%}"not": "a language"{%- endif -%}"""


def _translategemma() -> dict[str, types.ModuleType]:
    class Processor(_ChatTokenizer):
        chat_template = GEMMA_TEMPLATE
        tokenizer = _ChatTokenizer()

    processor = types.SimpleNamespace(from_pretrained=lambda repo, revision=None: Processor())
    return {
        "torch": _torch(),
        "transformers": _module(
            "transformers",
            AutoProcessor=processor,
            AutoModelForImageTextToText=_auto_model("image-text-to-text"),
        ),
    }


STUBS: dict[str, Callable[[], dict[str, types.ModuleType]]] = {
    "nllb": _nllb,
    "marian": _nllb,  # same Transformers entry points; Marian ignores the language tokens
    "prompted_lm": _prompted_lm,
    "translategemma": _translategemma,
}
DEFAULT_PAIR = {
    "nllb": ("fr", "en"),
    "marian": ("en", "ary"),
    "prompted_lm": ("fr", "en"),
    "translategemma": ("fr", "en"),
}
"""A pair each backend supports, for the rules every adapter must follow."""


@pytest.fixture
def build(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    """build(backend, **params) -> adapter instance, wired to stand-in libraries."""
    imported: list[str] = []

    def _build(backend: str, **params: Any) -> Any:
        for name, module in STUBS[backend]().items():
            monkeypatch.setitem(sys.modules, name, module)
        # Force a fresh import bound to the stand-ins, even if the real one was loaded.
        sys.modules.pop(f"s2st.backends.{backend}", None)
        registry._REGISTRY["translator"].pop(backend, None)
        imported.append(f"s2st.backends.{backend}")
        return registry.build("translator", backend, **params)

    CALLS.clear()
    REPLY[0] = " model output "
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
        mt = build(backend)
        CALLS.clear()
        src, tgt = DEFAULT_PAIR[backend]
        out = mt.translate(text, src, tgt)

        assert out == Translation("", src, tgt)
        assert not _calls("generate") and not _calls("tokenize")

    def test_decodes_greedily(self, build: Callable[..., Any], backend: str) -> None:
        build(backend).translate("un deux trois", *DEFAULT_PAIR[backend])

        call = _calls("generate")[0]
        assert call["do_sample"] is False
        assert call["num_beams"] == 1

    def test_reports_the_requested_languages_and_strips_the_text(
        self, build: Callable[..., Any], backend: str
    ) -> None:
        src, tgt = DEFAULT_PAIR[backend]
        out = build(backend).translate("un deux trois", src, tgt)

        assert out == Translation("model output", src, tgt)

    def test_unsupported_pair_names_backend_pair_and_supported(
        self, build: Callable[..., Any], backend: str
    ) -> None:
        mt = build(backend)
        CALLS.clear()
        with pytest.raises(ValueError) as info:
            mt.translate("hello", "tlh", "en")
        message = str(info.value)
        assert repr(backend) in message
        assert "'tlh' -> 'en'" in message
        assert "supported:" in message
        assert not _calls("generate")

    def test_max_new_tokens_grows_with_input_and_is_capped(
        self, build: Callable[..., Any], backend: str
    ) -> None:
        mt = build(backend, max_new_tokens=100)
        src, tgt = DEFAULT_PAIR[backend]
        mt.translate("mot " * 5, src, tgt)
        mt.translate("mot " * 15, src, tgt)
        mt.translate("mot " * 200, src, tgt)

        short, longer, capped = (c["max_new_tokens"] for c in _calls("generate"))
        assert short < longer < capped == 100

    def test_logs_when_generation_stops_at_the_budget(
        self, build: Callable[..., Any], backend: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        src, tgt = DEFAULT_PAIR[backend]
        with caplog.at_level("WARNING", logger="s2st.translator"):
            build(backend).translate("un deux trois", src, tgt)
            assert not caplog.records
            build(backend, max_new_tokens=1).translate("un deux trois", src, tgt)
        assert "may be truncated" in caplog.records[-1].getMessage()

    def test_refuses_input_longer_than_max_input_tokens(
        self, build: Callable[..., Any], backend: str
    ) -> None:
        mt = build(backend, max_input_tokens=10)
        with pytest.raises(ValueError, match="max_input_tokens=10"):
            mt.translate("mot " * 50, *DEFAULT_PAIR[backend])
        assert not _calls("generate")


def test_token_budget() -> None:
    assert token_budget(10, ratio=2.0, margin=16, cap=512) == 36
    assert token_budget(1000, ratio=2.0, margin=16, cap=512) == 512
    assert token_budget(0, ratio=2.0, margin=0, cap=512) == 1


# --- NLLB --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "flores"),
    [
        ("en", "eng_Latn"),
        ("EN-us", "eng_Latn"),
        ("fr", "fra_Latn"),
        ("ja", "jpn_Jpan"),
        ("ary", "ary_Arab"),  # Darija: Arabic script, the only one NLLB has
        ("ar", "arb_Arab"),  # Arabic means Modern Standard Arabic
        ("ara", "arb_Arab"),  # ISO 639-3 macrolanguage
        ("zh", "zho_Hans"),
        ("zho", "zho_Hans"),  # two scripts: the default one
        ("zho_Hant", "zho_Hant"),  # a FLORES code passes through
        ("eng", "eng_Latn"),
    ],
)
def test_nllb_maps_iso_codes_to_flores(build: Callable[..., Any], code: str, flores: str) -> None:
    build("nllb").translate("bonjour", code, "fr" if code != "fr" else "en")

    assert _calls("tokenize")[0]["src_lang"] == flores


def test_nllb_forces_the_target_language_token(build: Callable[..., Any]) -> None:
    out = build("nllb").translate("bonjour", "fr", "ary")

    vocab = {t: i + 10 for i, t in enumerate(NLLB_KNOWN)}
    assert _calls("generate")[0]["forced_bos_token_id"] == vocab["ary_Arab"]
    assert (out.source_language, out.target_language) == ("fr", "ary")


def test_nllb_supports_only_codes_the_checkpoint_knows(build: Callable[..., Any]) -> None:
    mt = build("nllb")

    assert mt.languages == sorted(NLLB_KNOWN)
    with pytest.raises(ValueError, match="'en' -> 'de'"):
        mt.translate("hello", "en", "de")  # deu_Latn is not in the stand-in vocabulary


def test_nllb_joins_segmented_japanese_and_chinese(build: Callable[..., Any]) -> None:
    mt = build("nllb")
    REPLY[0] = "他 の 専門家 たち の よう に , 2016 年 の Bob Dylan 。"

    assert mt.translate("x", "en", "ja").text == "他の専門家たちのように , 2016 年の Bob Dylan 。"
    assert mt.translate("x", "en", "zh").text == "他の専門家たちのように , 2016 年の Bob Dylan 。"
    assert mt.translate("x", "en", "fr").text == REPLY[0]  # spaced scripts untouched
    assert build("nllb", join_cjk=False).translate("x", "en", "ja").text == REPLY[0]


def test_nllb_loads_with_the_requested_dtype_and_device(build: Callable[..., Any]) -> None:
    build("nllb", model="facebook/nllb-200-3.3B", revision="abc", dtype="float16", device="cpu")

    load = _calls("load_model")[0]
    assert (load["repo"], load["revision"], load["dtype"]) == (
        "facebook/nllb-200-3.3B",
        "abc",
        "float16",
    )
    assert _calls("to")[0]["device"] == "cpu"


# --- Marian (Terjman) ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "target"), [("ary", "en"), ("fr", "en"), ("en", "ar"), ("en", "fr"), ("fr", "ary")]
)
def test_terjman_refuses_everything_but_english_to_darija(
    build: Callable[..., Any], source: str, target: str
) -> None:
    mt = build("marian")
    with pytest.raises(ValueError, match="en -> ary only"):
        mt.translate("hello", source, target)
    assert not _calls("generate")


def test_terjman_accepts_regional_codes_and_sends_the_text_unchanged(
    build: Callable[..., Any],
) -> None:
    out = build("marian").translate(" Hello there ", "en-GB", "ary")

    assert _calls("tokenize")[0]["text"] == "Hello there"
    assert "forced_bos_token_id" not in _calls("generate")[0]
    assert (out.source_language, out.target_language) == ("en-GB", "ary")


def test_marian_pair_and_model_are_parameters(build: Callable[..., Any]) -> None:
    mt = build(
        "marian", model="Helsinki-NLP/opus-mt-fr-en", source_language="fr", target_language="en"
    )
    assert mt.translate("bonjour", "fr", "en").text == "model output"
    assert _calls("load_model")[0]["repo"] == "Helsinki-NLP/opus-mt-fr-en"
    with pytest.raises(ValueError, match="fr -> en only"):
        mt.translate("hello", "en", "ary")


# --- prompted LLMs: Hy-MT3 and Atlas-Chat -----------------------------------------------------

ATLAS = "MBZUAI-Paris/Atlas-Chat-2B"


def _user_message() -> str:
    return _calls("chat_template")[0]["messages"][0]["content"]


def test_hy_mt_uses_the_model_card_prompt_with_the_full_target_name(
    build: Callable[..., Any],
) -> None:
    mt = build("prompted_lm")
    mt.translate("  Hello world  ", "en", "ja")

    assert mt.prompt_format == "hy-mt"
    assert _user_message() == (
        "Translate the following text into Japanese. Note that you should only output the "
        "translated result without any additional explanation:\n\nHello world"
    )
    template = _calls("chat_template")[0]
    assert template["add_generation_prompt"] is True and template["return_dict"] is True


def test_hy_mt_uses_the_chinese_prompt_when_chinese_is_involved(
    build: Callable[..., Any],
) -> None:
    mt = build("prompted_lm")
    mt.translate("今天天气真好", "zh", "en")
    mt.translate("Hello", "en", "zh")

    first, second = (c["messages"][0]["content"] for c in _calls("chat_template"))
    assert (
        first == "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n今天天气真好"
    )
    assert second.startswith("将以下文本翻译为中文，")


@pytest.mark.parametrize(("source", "target"), [("en", "ary"), ("ary", "en"), ("fr", "fr")])
def test_hy_mt_refuses_darija_and_same_language(
    build: Callable[..., Any], source: str, target: str
) -> None:
    with pytest.raises(ValueError, match="'prompted_lm' does not support"):
        build("prompted_lm").translate("hello", source, target)


def test_decodes_only_the_new_tokens_and_cleans_the_answer(build: Callable[..., Any]) -> None:
    mt = build("prompted_lm")
    REPLY[0] = 'Translation: "Bonjour le monde."\n\nThis greets everyone.'
    out = mt.translate("Hello world.", "en", "fr")

    assert _calls("decode")[0] == {"fn": "decode", "n_ids": 5, "skip_special_tokens": True}
    assert out.text == "Bonjour le monde."


def test_budget_counts_source_tokens_not_the_prompt(build: Callable[..., Any]) -> None:
    build("prompted_lm", new_tokens_per_input_token=2.0, new_tokens_margin=32).translate(
        "one two three", "en", "fr"
    )
    assert _calls("tokenize")[0] == {
        "fn": "tokenize", "text": "one two three", "add_special_tokens": False
    }  # fmt: skip
    assert _calls("generate")[0]["max_new_tokens"] == 2 * 3 + 32


def test_repetition_penalty_is_left_to_the_checkpoint_unless_given(
    build: Callable[..., Any],
) -> None:
    build("prompted_lm").translate("hello", "en", "fr")
    build("prompted_lm", repetition_penalty=1.0).translate("hello", "en", "fr")

    default, given = _calls("generate")
    assert "repetition_penalty" not in default
    assert given["repetition_penalty"] == 1.0


@pytest.mark.parametrize(
    ("source", "target", "instruction"),
    [
        ("en", "ary", "ترجم من الإنجليزية للدارجة:"),
        ("ary", "en", "ترجم من الدارجة للإنجليزية:"),
        ("fr", "ary", "ترجم من الفرنساوية للدارجة:"),
        ("ary", "fr", "ترجم من الدارجة للفرنساوية:"),
        ("ar", "ary", "ترجم من الفصحى للدارجة:"),
        ("ary", "ar", "ترجم من الدارجة للفصحى:"),
    ],
)
def test_atlas_chat_uses_the_darijabench_prompt(
    build: Callable[..., Any], source: str, target: str, instruction: str
) -> None:
    mt = build("prompted_lm", model=ATLAS)
    mt.translate("salam", source, target)

    assert mt.prompt_format == "atlas-chat"
    assert _user_message() == f"{instruction}\nsalam"


@pytest.mark.parametrize(
    ("source", "target"), [("en", "fr"), ("fr", "en"), ("ary", "ja"), ("ja", "ary"), ("ary", "ary")]
)
def test_atlas_chat_refuses_pairs_without_exactly_one_darija_side(
    build: Callable[..., Any], source: str, target: str
) -> None:
    with pytest.raises(ValueError, match="ary -> en, fr, ar"):
        build("prompted_lm", model=ATLAS).translate("salam", source, target)


def test_atlas_chat_drops_a_darija_label(build: Callable[..., Any]) -> None:
    REPLY[0] = "بالدارجة: كيداير؟"
    assert build("prompted_lm", model=ATLAS).translate("How are you?", "en", "ary").text == (
        "كيداير؟"
    )


def test_prompt_format_comes_from_the_model_id_or_must_be_given(
    build: Callable[..., Any],
) -> None:
    assert build("prompted_lm", model="tencent/Hy-MT3-7B").prompt_format == "hy-mt"
    assert build("prompted_lm", model="me/ft", prompt_format="atlas-chat").prompt_format == (
        "atlas-chat"
    )
    with pytest.raises(ValueError, match="no known prompt format"):
        build("prompted_lm", model="me/some-llm")
    with pytest.raises(ValueError, match="unknown prompt_format"):
        build("prompted_lm", prompt_format="chatml")


# --- TranslateGemma ----------------------------------------------------------------------------


def test_translategemma_sends_the_model_card_message(build: Callable[..., Any]) -> None:
    build("translategemma").translate("  Bonjour  ", "fr", "en-GB")

    call = _calls("chat_template")[0]
    assert call["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": "fr",
                    "target_lang_code": "en",
                    "text": "Bonjour",
                }
            ],
        }
    ]
    assert call["tokenize"] is True and call["add_generation_prompt"] is True
    assert _calls("decode")[0]["n_ids"] == 5  # only the new tokens


def test_translategemma_reads_its_languages_from_the_template(build: Callable[..., Any]) -> None:
    build("translategemma")  # imports the module against the stand-ins
    names = sys.modules["s2st.backends.translategemma"].template_languages(GEMMA_TEMPLATE)
    assert names["ar-MA"] == "Arabic" and names["ja"] == "Japanese"
    assert "not" not in names  # only the table at the top counts


@pytest.mark.parametrize(("source", "target"), [("en", "ary"), ("ary", "en"), ("eng", "fr")])
def test_translategemma_refuses_codes_the_template_lacks(
    build: Callable[..., Any], source: str, target: str
) -> None:
    with pytest.raises(ValueError, match="'translategemma' does not support"):
        build("translategemma").translate("hello", source, target)
    assert not _calls("chat_template")


def test_translategemma_language_overrides(build: Callable[..., Any]) -> None:
    mt = build("translategemma", language_overrides={"ary": "ar-MA", "zh": "zh-TW"})
    out = mt.translate("hello", "en", "ary")
    mt.translate("hello", "en", "zh")

    first, second = (c["messages"][0]["content"][0] for c in _calls("chat_template"))
    assert first["target_lang_code"] == "ar-MA" and second["target_lang_code"] == "zh-TW"
    assert out.target_language == "ary"
    with pytest.raises(ValueError, match="does not know"):
        build("translategemma", language_overrides={"ary": "ary-MA"})


def test_translategemma_cleans_a_language_label(build: Callable[..., Any]) -> None:
    REPLY[0] = "English: Hello"
    assert build("translategemma").translate("Bonjour", "fr", "en").text == "Hello"


# --- pivot -------------------------------------------------------------------------------------


class Recorder:
    """A hop: appends _<target> to each word, records calls, refuses the pairs in `refuses`."""

    def __init__(self, tag: str, refuses: list[list[str]] | None = None) -> None:
        self.tag = tag
        self.refuses = [tuple(p) for p in refuses or []]

    def translate(self, text: str, source_language: str, target_language: str) -> Translation:
        if (source_language, target_language) in self.refuses:
            raise ValueError(f"{self.tag} refuses {source_language} -> {target_language}")
        _record("hop", tag=self.tag, text=text, source=source_language, target=target_language)
        out = " ".join(f"{w}_{target_language}" for w in text.split())
        return Translation(out, source_language, target_language)


@pytest.fixture
def pivot(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """pivot(first_params, second_params, **pivot_params) -> a pivot over two Recorders."""
    snapshot = {kind: dict(entries) for kind, entries in registry._REGISTRY.items()}
    monkeypatch.setattr(registry, "_REGISTRY", snapshot)
    # Force a fresh import, so pivot registers itself in this test's registry.
    monkeypatch.delitem(sys.modules, "s2st.backends.pivot", raising=False)
    snapshot["translator"].pop("pivot", None)
    registry.register("translator", "recorder")(Recorder)
    CALLS.clear()

    def _pivot(first: dict | None = None, second: dict | None = None, **params: Any) -> Any:
        return registry.build(
            "translator",
            "pivot",
            first={"name": "recorder", "params": {"tag": "A", **(first or {})}},
            second={"name": "recorder", "params": {"tag": "B", **(second or {})}},
            **params,
        )

    return _pivot


def test_pivot_makes_two_hops_and_reports_the_original_languages(
    pivot: Callable[..., Any],
) -> None:
    out = pivot().translate("salam", "ary", "ja")

    assert [(c["tag"], c["source"], c["target"], c["text"]) for c in _calls("hop")] == [
        ("A", "ary", "en", "salam"),
        ("B", "en", "ja", "salam_en"),
    ]
    assert out == Translation("salam_en_ja", "ary", "ja")


@pytest.mark.parametrize(
    ("source", "target", "hop"),
    [("en", "ja", ("B", "en", "ja")), ("ary", "en", ("A", "ary", "en"))],
)
def test_pivot_makes_one_hop_when_a_side_is_the_pivot(
    pivot: Callable[..., Any], source: str, target: str, hop: tuple[str, str, str]
) -> None:
    out = pivot().translate("salam", source, target)

    assert [(c["tag"], c["source"], c["target"]) for c in _calls("hop")] == [hop]
    assert (out.source_language, out.target_language) == (source, target)


def test_pivot_language_is_a_parameter_and_regions_still_match(pivot: Callable[..., Any]) -> None:
    mt = pivot(pivot_language="fr")
    assert mt.route("ary", "ja") == [("first", "ary", "fr"), ("second", "fr", "ja")]
    assert mt.route("fr-FR", "ja") == [("second", "fr", "ja")]


def test_pivot_blank_text_calls_no_hop(pivot: Callable[..., Any]) -> None:
    assert pivot().translate("  ", "ary", "ja") == Translation("", "ary", "ja")
    assert not _calls("hop")


@pytest.mark.parametrize(
    ("first", "second", "hop"),
    [({"refuses": [["ary", "en"]]}, None, "first"), (None, {"refuses": [["en", "ja"]]}, "second")],
)
def test_pivot_names_the_hop_that_refused(
    pivot: Callable[..., Any], first: dict | None, second: dict | None, hop: str
) -> None:
    with pytest.raises(ValueError) as info:
        pivot(first, second).translate("salam", "ary", "ja")
    message = str(info.value)
    assert "'pivot'" in message and "'ary' -> 'ja'" in message
    assert f"the {hop} hop (recorder" in message and "refuses" in message


@pytest.mark.parametrize("spec", ["nllb", {"params": {}}, {"name": "recorder", "model": "x"}])
def test_pivot_rejects_a_malformed_hop(pivot: Callable[..., Any], spec: Any) -> None:
    with pytest.raises(ValueError, match="'first'"):
        registry.build("translator", "pivot", first=spec, second={"name": "recorder"})


def test_pivot_over_the_fake_translator(pivot: Callable[..., Any]) -> None:
    fake = {"name": "fake"}
    out = registry.build("translator", "pivot", first=fake, second=fake).translate(
        "w0 w1", "ary", "ja"
    )
    assert out == Translation("w0_en_ja w1_en_ja", "ary", "ja")


# --- output cleaning (LLM backends) ------------------------------------------------------------


class TestCleaning:
    """One test per rule in _mt.clean_llm_output, in the order the rules run."""

    def test_drops_think_blocks(self) -> None:
        assert clean_llm_output("<think>hmm, French</think>\nBonjour", "Hello") == "Bonjour"

    def test_keeps_what_follows_a_lone_closing_think_tag(self) -> None:
        assert clean_llm_output("reasoning...</think>Bonjour", "Hello") == "Bonjour"

    def test_drops_leftover_chat_markers(self) -> None:
        raw = "Bonjour<end_of_turn><|im_end|><｜hy_place▁holder▁no▁2｜>"
        assert clean_llm_output(raw, "Hello") == "Bonjour"

    def test_keeps_only_the_first_paragraph_when_the_source_has_one(self) -> None:
        raw = "Bonjour le monde.\n\nThis is a greeting in French."
        assert clean_llm_output(raw, "Hello world.") == "Bonjour le monde."

    def test_keeps_every_paragraph_when_the_source_has_several(self) -> None:
        raw = "Bonjour.\n\nAu revoir."
        assert clean_llm_output(raw, "Hello.\n\nGoodbye.") == raw

    def test_drops_a_trailing_note_line(self) -> None:
        raw = "Bonjour le monde.\nNote: 'monde' means world."
        assert clean_llm_output(raw, "Hello world.") == "Bonjour le monde."

    def test_drops_a_preface_line(self) -> None:
        raw = "Here is the translation into French:\nBonjour le monde."
        assert clean_llm_output(raw, "Hello world.") == "Bonjour le monde."

    def test_keeps_a_single_line_that_merely_ends_with_a_colon(self) -> None:
        assert clean_llm_output("Voici la traduction :", "Here is the translation:") == (
            "Voici la traduction :"
        )

    @pytest.mark.parametrize("label", ["Translation:", "French :", "**Translation:**", "الترجمة:"])
    def test_drops_a_leading_label(self, label: str) -> None:
        assert clean_llm_output(f"{label} Bonjour", "Hello", labels=["French"]) == "Bonjour"

    def test_keeps_a_label_word_that_is_not_a_label(self) -> None:
        assert clean_llm_output("French people say bonjour", "x", labels=["French"]) == (
            "French people say bonjour"
        )

    @pytest.mark.parametrize("quoted", ['"Bonjour"', "“Bonjour”", "«Bonjour»", "「Bonjour」"])
    def test_unwraps_quotes_the_source_did_not_have(self, quoted: str) -> None:
        assert clean_llm_output(quoted, "Hello") == "Bonjour"

    def test_keeps_quotes_the_source_had(self) -> None:
        assert clean_llm_output("« Bonjour »", "« Hello »") == "« Bonjour »"

    def test_leaves_a_clean_answer_alone(self) -> None:
        assert clean_llm_output("  Bonjour, le monde !  ", "Hello, world!") == "Bonjour, le monde !"
