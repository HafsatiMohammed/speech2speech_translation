"""Translator backend: a chat LLM asked to translate with a plain-text prompt.

One calling convention, several models: AutoModelForCausalLM, the
checkpoint's own chat template, one user message holding an instruction and
the text, greedy decoding, and only the newly generated tokens decoded. What
differs between models is the prompt and the language names it uses; that is
a `prompt_format`, chosen from the model id when not given:

- "hy-mt": tencent/Hy-MT3-* (default tencent/Hy-MT3-1.8B). 102 languages,
  any pair. The template from the model card, with the target language's full
  English name ("Translate the following text into Japanese. Note that you
  should only output the translated result without any additional
  explanation:\n\n<text>"). When Chinese is the source or the target, the
  card's Chinese prompt with the Chinese name is used instead, as the card
  says names follow the prompt's language. No Darija: Arabic means MSA.
- "atlas-chat": MBZUAI-Paris/Atlas-Chat-* (2B, 9B). Darija <-> English,
  French and MSA, the six directions the authors evaluate. The prompt is the
  one in their DarijaBench evaluation set (MBZUAI-Paris/DarijaBench), in
  Darija: "ترجم من الإنجليزية للدارجة:\n<text>".

Quirks absorbed here:
- Both checkpoints' generation_config sample (Hy-MT3: temperature 0.7,
  top_k 20, top_p 0.6-0.8, repetition_penalty 1.05). Decoding here is greedy;
  the repetition penalty is kept from the checkpoint unless `repetition_penalty`
  is given, since it does not make decoding random.
- The answer is cleaned (`_mt.clean_llm_output`): think blocks, chat markers,
  explanations after a blank line, "Note:" lines, a "Translation:" preface or
  label, wrapping quotes.
- Hy-MT3's card loads with trust_remote_code=True, but the repo ships no code
  (hunyuan_v1_dense is native in transformers >= 5.6), so it is not passed.
- Licences: Hy-MT3 Apache-2.0 (LICENSE.txt adds no restriction); Atlas-Chat
  Gemma Terms of Use (it is a Gemma 2 fine-tune).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from s2st.backends._mt import (
    GREEDY,
    check_input_length,
    clean_llm_output,
    describe_codes,
    empty_translation,
    is_blank,
    normalize_code,
    pick_device,
    pick_dtype,
    token_budget,
    unsupported_pair,
    warn_if_truncated,
)
from s2st.registry import register
from s2st.types import Translation

NAME = "prompted_lm"

# Hy-MT3 README, "Supported Languages": ISO code -> (English name, Chinese name). 99 codes:
# the README's 102 count zh-TR, kk-Cyrl and mn-Cyrl separately.
# The README writes zh-TR, kk-Cyrl and mn-Cyrl for script variants; the pipeline sends
# bare codes, so kk and mn take the README's default entry and zh is Simplified.
HY_LANGUAGES = {
    "zh": ("Chinese", "中文"), "en": ("English", "英语"), "fr": ("French", "法语"),
    "pt": ("Portuguese", "葡萄牙语"), "es": ("Spanish", "西班牙语"), "ja": ("Japanese", "日语"),
    "tr": ("Turkish", "土耳其语"), "ru": ("Russian", "俄语"), "ar": ("Arabic", "阿拉伯语"),
    "ko": ("Korean", "韩语"), "th": ("Thai", "泰语"), "it": ("Italian", "意大利语"),
    "de": ("German", "德语"), "vi": ("Vietnamese", "越南语"), "ms": ("Malay", "马来语"),
    "id": ("Indonesian", "印尼语"), "tl": ("Filipino", "菲律宾语"), "hi": ("Hindi", "印地语"),
    "pl": ("Polish", "波兰语"), "cs": ("Czech", "捷克语"), "nl": ("Dutch", "荷兰语"),
    "km": ("Khmer", "高棉语"), "my": ("Burmese", "缅甸语"), "fa": ("Persian", "波斯语"),
    "gu": ("Gujarati", "古吉拉特语"), "ur": ("Urdu", "乌尔都语"), "te": ("Telugu", "泰卢固语"),
    "mr": ("Marathi", "马拉地语"), "he": ("Hebrew", "希伯来语"), "bn": ("Bengali", "孟加拉语"),
    "ta": ("Tamil", "泰米尔语"), "uk": ("Ukrainian", "乌克兰语"), "bo": ("Tibetan", "藏语"),
    "kk": ("Kazakh", "哈萨克语"), "mn": ("Mongolian", "蒙古语"), "ug": ("Uyghur", "维吾尔语"),
    "yue": ("Cantonese", "粤语"), "el": ("Greek", "希腊语"), "ro": ("Romanian", "罗马尼亚语"),
    "hu": ("Hungarian", "匈牙利语"), "bg": ("Bulgarian", "保加利亚语"),
    "sr": ("Serbian", "塞尔维亚语"), "hr": ("Croatian", "克罗地亚语"),
    "sk": ("Slovak", "斯洛伐克语"), "sl": ("Slovenian", "斯洛文尼亚语"),
    "sq": ("Albanian", "阿尔巴尼亚语"), "mk": ("Macedonian", "马其顿语"),
    "be": ("Belarusian", "白俄罗斯语"), "lt": ("Lithuanian", "立陶宛语"),
    "lv": ("Latvian", "拉脱维亚语"), "et": ("Estonian", "爱沙尼亚语"), "fi": ("Finnish", "芬兰语"),
    "sv": ("Swedish", "瑞典语"), "da": ("Danish", "丹麦语"), "nb": ("Norwegian", "挪威语"),
    "nn": ("Norwegian Nynorsk", "新挪威语"), "is": ("Icelandic", "冰岛语"),
    "ga": ("Irish", "爱尔兰语"), "gd": ("Scottish Gaelic", "苏格兰盖尔语"),
    "cy": ("Welsh", "威尔士语"), "ca": ("Catalan", "加泰罗尼亚语"),
    "gl": ("Galician", "加利西亚语"), "eu": ("Basque", "巴斯克语"),
    "af": ("Afrikaans", "南非荷兰语"), "lb": ("Luxembourgish", "卢森堡语"),
    "mt": ("Maltese", "马耳他语"), "eo": ("Esperanto", "世界语"), "yi": ("Yiddish", "意第绪语"),
    "hy": ("Armenian", "亚美尼亚语"), "ka": ("Georgian", "格鲁吉亚语"),
    "az": ("Azerbaijani", "阿塞拜疆语"), "uz": ("Uzbek", "乌兹别克语"),
    "ky": ("Kyrgyz", "吉尔吉斯语"), "tk": ("Turkmen", "土库曼语"), "tg": ("Tajik", "塔吉克语"),
    "tt": ("Tatar", "鞑靼语"), "ba": ("Bashkir", "巴什基尔语"), "ku": ("Kurdish", "库尔德语"),
    "ckb": ("Central Kurdish", "中库尔德语"), "ps": ("Pashto", "普什图语"),
    "si": ("Sinhala", "僧伽罗语"), "pa": ("Punjabi", "旁遮普语"), "sd": ("Sindhi", "信德语"),
    "as": ("Assamese", "阿萨姆语"), "or": ("Odia", "奥里亚语"), "kn": ("Kannada", "卡纳达语"),
    "ml": ("Malayalam", "马拉雅拉姆语"), "sa": ("Sanskrit", "梵语"), "lo": ("Lao", "老挝语"),
    "jv": ("Javanese", "爪哇语"), "su": ("Sundanese", "巽他语"), "ceb": ("Cebuano", "宿务语"),
    "war": ("Waray", "瓦瑞语"), "sw": ("Swahili", "斯瓦希里语"), "am": ("Amharic", "阿姆哈拉语"),
    "so": ("Somali", "索马里语"), "mg": ("Malagasy", "马达加斯加语"),
    "ht": ("Haitian Creole", "海地克里奥尔语"), "ne": ("Nepali", "尼泊尔语"),
}  # fmt: skip

# DarijaBench: the language names its prompts use, in Darija.
ATLAS_LANGUAGES = {"ary": "الدارجة", "en": "الإنجليزية", "fr": "الفرنساوية", "ar": "الفصحى"}


@dataclass(frozen=True)
class PromptFormat:
    supports: Callable[[str, str], bool]
    """(source, target) as normalized ISO codes -> can this model do it?"""
    supported: str
    """Human-readable list, for the ValueError."""
    prompt: Callable[[str, str, str], str]
    """(text, source, target) -> the user message."""
    labels: Callable[[str], list[str]]
    """target -> names that may prefix the answer as "<name>:"."""


def _hy_prompt(text: str, source: str, target: str) -> str:
    if "zh" in (source, target):
        name = HY_LANGUAGES[target][1]
        return f"将以下文本翻译为{name}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"
    name = HY_LANGUAGES[target][0]
    return (
        f"Translate the following text into {name}. Note that you should only output the "
        f"translated result without any additional explanation:\n\n{text}"
    )


def _hy_context_prompt(text: str, target: str, context: str) -> str:
    """The card's "Structured Data 2" (background information) template, English version.

    Used for streaming: `context` is the preceding source sentences and their
    committed translations; only `text` is to be translated.
    """
    if target == "zh":
        name = HY_LANGUAGES[target][1]
        return (
            f"【背景信息】\n{context}\n\n请结合背景信息将以下文本翻译为{name}。\n\n"
            f"【待翻译文本】\n{text}"
        )
    name = HY_LANGUAGES[target][0]
    return (
        f"[Background Information]\n{context}\n\nPlease translate the following text into "
        f"{name}, taking the provided background information into consideration.\n\n"
        f"[Source Text]\n{text}"
    )


def _atlas_prompt(text: str, source: str, target: str) -> str:
    # "ل" + "الدارجة" is written "للدارجة": the article's alif drops after the preposition.
    to_target = "ل" + ATLAS_LANGUAGES[target][1:]
    return f"ترجم من {ATLAS_LANGUAGES[source]} {to_target}:\n{text}"


def _atlas_supports(source: str, target: str) -> bool:
    others = {"en", "fr", "ar"}
    return (source == "ary" and target in others) or (target == "ary" and source in others)


PROMPT_FORMATS = {
    "hy-mt": PromptFormat(
        supports=lambda s, t: s in HY_LANGUAGES and t in HY_LANGUAGES and s != t,
        supported=describe_codes(HY_LANGUAGES),
        prompt=_hy_prompt,
        labels=lambda t: list(HY_LANGUAGES[t]),
    ),
    "atlas-chat": PromptFormat(
        supports=_atlas_supports,
        supported="ary -> en, fr, ar and en, fr, ar -> ary (ar is MSA)",
        prompt=_atlas_prompt,
        labels=lambda t: [ATLAS_LANGUAGES[t], "ب" + ATLAS_LANGUAGES[t]],
    ),
}
MODEL_FORMATS = {"tencent/hy-mt": "hy-mt", "mbzuai-paris/atlas-chat": "atlas-chat"}
"""Model id prefix (lower case) -> prompt format, when `prompt_format` is not given."""


def format_for(model: str, prompt_format: str | None) -> str:
    if prompt_format is None:
        lowered = model.lower()
        prompt_format = next((f for p, f in MODEL_FORMATS.items() if lowered.startswith(p)), None)
        if prompt_format is None:
            raise ValueError(
                f"translator backend {NAME!r}: no known prompt format for model {model!r}; "
                f"pass prompt_format, one of {sorted(PROMPT_FORMATS)}"
            )
    if prompt_format not in PROMPT_FORMATS:
        raise ValueError(
            f"translator backend {NAME!r}: unknown prompt_format {prompt_format!r}; "
            f"one of {sorted(PROMPT_FORMATS)}"
        )
    return prompt_format


@register("translator", NAME)
class PromptedLMTranslator:
    def __init__(
        self,
        model: str = "tencent/Hy-MT3-1.8B",
        prompt_format: str | None = None,
        revision: str | None = None,
        device: str = "mps",
        dtype: str = "bfloat16",
        max_new_tokens: int = 512,
        new_tokens_per_input_token: float = 3.0,
        new_tokens_margin: int = 32,
        max_input_tokens: int = 2048,
        repetition_penalty: float | None = None,
    ) -> None:
        """
        prompt_format: "hy-mt" or "atlas-chat"; None picks it from the model id.
        dtype: torch dtype name; both families were trained in bfloat16.
        max_new_tokens: the cap. The budget per call is
            new_tokens_per_input_token * source-text tokens + new_tokens_margin, capped here.
        max_input_tokens: a prompt (instruction + text) longer than this raises
            ValueError instead of being truncated.
        repetition_penalty: None keeps the checkpoint's generation_config value.
        """
        self.prompt_format = format_for(model, prompt_format)
        self._format = PROMPT_FORMATS[self.prompt_format]
        self._device = pick_device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        loaded = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=pick_dtype(dtype)
        )
        self._model = loaded.to(self._device).eval()
        self._cap = max_new_tokens
        self._ratio = new_tokens_per_input_token
        self._margin = new_tokens_margin
        self._max_input = max_input_tokens
        self._extra = (
            {} if repetition_penalty is None else {"repetition_penalty": repetition_penalty}
        )

    def translate(self, text: str, source_language: str, target_language: str) -> Translation:
        src, tgt = normalize_code(source_language), normalize_code(target_language)
        if not self._format.supports(src, tgt):
            raise unsupported_pair(NAME, source_language, target_language, self._format.supported)
        if is_blank(text):
            return empty_translation(source_language, target_language)

        source_text = text.strip()
        prompt = self._format.prompt(source_text, src, tgt)
        return self._generate(prompt, source_text, source_language, target_language)

    def _generate(
        self, prompt: str, source_text: str, source_language: str, target_language: str
    ) -> Translation:
        tgt = normalize_code(target_language)
        messages = [{"role": "user", "content": prompt}]
        inputs = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        prompt_len = int(inputs["input_ids"].shape[-1])
        check_input_length(NAME, prompt_len, self._max_input)
        n_source = len(self._tokenizer(source_text, add_special_tokens=False)["input_ids"])
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        budget = token_budget(n_source, self._ratio, self._margin, self._cap)
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=budget,
                **GREEDY,
                **self._extra,
            )
        warn_if_truncated(NAME, int(output_ids.shape[-1]) - prompt_len, budget)
        answer = self._tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True)
        out = clean_llm_output(answer, source_text, labels=self._format.labels(tgt))
        return Translation(out, source_language, target_language)

    def translate_in_context(
        self,
        text: str,
        source_language: str,
        target_language: str,
        context: Sequence[tuple[str, str]],
    ) -> Translation:
        """ports.ContextualTranslator for Hy-MT: earlier (source, translation) pairs as background.

        Other formats, and an empty context, fall back to `translate`.
        """
        if self.prompt_format != "hy-mt" or not context:
            return self.translate(text, source_language, target_language)
        src, tgt = normalize_code(source_language), normalize_code(target_language)
        if not self._format.supports(src, tgt):
            raise unsupported_pair(NAME, source_language, target_language, self._format.supported)
        if is_blank(text):
            return empty_translation(source_language, target_language)
        background = "\n".join(f"{s} => {t}" for s, t in context if s.strip())
        source_text = text.strip()
        prompt = _hy_context_prompt(source_text, tgt, background)
        return self._generate(prompt, source_text, source_language, target_language)
