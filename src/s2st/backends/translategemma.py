"""Translator backend: Google TranslateGemma (google/translategemma-*-it) through Transformers.

Called exactly as the model card says: AutoProcessor + AutoModelForImageTextToText,
one user message whose content is a list with exactly one entry
{"type": "text", "source_lang_code", "target_lang_code", "text"}, the
checkpoint's chat template (which writes the translation instruction), greedy
decoding, and only the new tokens decoded. The 4B (default), 12B and 27B
checkpoints are called the same way.

Language codes: the chat template carries its own table of accepted codes
(ISO 639-1, optionally with a region: "en", "de-DE"; ~500 entries) and fails
on anything else. That table is read from the loaded template, so the
supported set is the checkpoint's own; the pipeline's code is sent as is when
the table has it. ISO 639-3 codes are not in the table, and there is no
Darija: `ary` is refused. `ar-MA` exists but the template names it "Arabic",
i.e. it asks for Arabic as written in Morocco, not Darija. To send it anyway,
map it explicitly: `language_overrides: {ary: ar-MA}`.

Quirks absorbed here:
- The template raises a Jinja error for an unknown code; the adapter checks
  first and raises the port's ValueError.
- generation_config samples (top_k 64, top_p 0.95); decoding here is greedy,
  which is also what the model card's own example does.
- The card gives a total input context of 2K tokens: a longer prompt is
  refused (max_input_tokens), never truncated.
- The answer is cleaned (`_mt.clean_llm_output`), like the other LLM backends.
- Gated on Hugging Face (Gemma Terms of Use: accept them on the model page).
"""

from __future__ import annotations

import re

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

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

NAME = "translategemma"

_TEMPLATE_ENTRY = re.compile(r'"([A-Za-z]{2,3}(?:-[A-Za-z0-9]+)*)":\s*"([^"]+)"')


def template_languages(chat_template: str) -> dict[str, str]:
    """The {code: name} table at the top of the TranslateGemma chat template."""
    head = chat_template.split("-%}", 1)[0]  # the `{%- set languages = {...} -%}` block
    return dict(_TEMPLATE_ENTRY.findall(head))


@register("translator", NAME)
class TranslateGemmaTranslator:
    def __init__(
        self,
        model: str = "google/translategemma-4b-it",
        revision: str | None = None,
        device: str = "mps",
        dtype: str = "bfloat16",
        max_new_tokens: int = 512,
        new_tokens_per_input_token: float = 3.0,
        new_tokens_margin: int = 32,
        max_input_tokens: int = 2048,
        language_overrides: dict[str, str] | None = None,
    ) -> None:
        """
        max_new_tokens: the cap. The budget per call is
            new_tokens_per_input_token * source-text tokens + new_tokens_margin, capped here.
        max_input_tokens: a prompt longer than this raises ValueError (the card: 2K context).
        language_overrides: pipeline code -> template code, for codes the template
            lacks or should be sent differently, e.g. {"ary": "ar-MA"} or {"zh": "zh-TW"}.
        """
        self._device = pick_device(device)
        self._processor = AutoProcessor.from_pretrained(model, revision=revision)
        loaded = AutoModelForImageTextToText.from_pretrained(
            model, revision=revision, dtype=pick_dtype(dtype)
        )
        self._model = loaded.to(self._device).eval()
        self._names = template_languages(self._processor.chat_template or "")
        if not self._names:
            raise RuntimeError(f"translator backend {NAME!r}: no language table in the template")
        self._overrides = {normalize_code(k): v for k, v in (language_overrides or {}).items()}
        unknown = sorted(v for v in self._overrides.values() if v not in self._names)
        if unknown:
            raise ValueError(
                f"translator backend {NAME!r}: language_overrides use codes the chat template "
                f"does not know: {unknown}"
            )
        self._cap = max_new_tokens
        self._ratio = new_tokens_per_input_token
        self._margin = new_tokens_margin
        self._max_input = max_input_tokens

    def _code(self, language: str) -> str | None:
        code = normalize_code(language)
        if code in self._overrides:
            return self._overrides[code]
        return code if code in self._names else None

    def translate(self, text: str, source_language: str, target_language: str) -> Translation:
        src, tgt = self._code(source_language), self._code(target_language)
        if src is None or tgt is None:
            plain = (c for c in self._names if "-" not in c)
            raise unsupported_pair(NAME, source_language, target_language, describe_codes(plain))
        if is_blank(text):
            return empty_translation(source_language, target_language)

        source_text = text.strip()
        content = {"type": "text", "source_lang_code": src, "target_lang_code": tgt}
        messages = [{"role": "user", "content": [{**content, "text": source_text}]}]
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        prompt_len = int(inputs["input_ids"].shape[-1])
        check_input_length(NAME, prompt_len, self._max_input)
        tokenizer = self._processor.tokenizer
        n_source = len(tokenizer(source_text, add_special_tokens=False)["input_ids"])
        inputs = inputs.to(self._device)
        budget = token_budget(n_source, self._ratio, self._margin, self._cap)
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=budget,
                **GREEDY,
            )
        warn_if_truncated(NAME, int(output_ids.shape[-1]) - prompt_len, budget)
        answer = self._processor.decode(output_ids[0][prompt_len:], skip_special_tokens=True)
        labels = [self._names[tgt]]
        out = clean_llm_output(answer, source_text, labels=labels)
        return Translation(out, source_language, target_language)
