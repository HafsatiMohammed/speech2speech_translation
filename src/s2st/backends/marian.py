"""Translator backend: one-direction MarianMT checkpoints through Transformers.

Default: atlasia/Terjman-Large-v2.0, English -> Darija (Moroccan Arabic, in
Arabic script). A Marian checkpoint knows one source and one target language
and takes no language token: the text goes in as is. So the pair is a
constructor parameter, and every other pair is refused. Any opus-mt style
checkpoint is called the same way (model: Helsinki-NLP/opus-mt-fr-en,
source_language: fr, target_language: en).

Why not the NLLB module: Terjman is a MarianMTModel (separate source and
target SentencePiece models, no FLORES language tokens, no forced BOS).

Quirks absorbed here:
- Terjman's tokenizer_config says source_lang "en", target_lang "ar". The
  output is Darija, not MSA; the pair defaults to en -> ary from the model card.
- Its generation_config asks for beam search (num_beams 4) and a max_length
  of 512; decoding here is greedy (GREEDY) and max_new_tokens scales with the input.
- model_max_length is 512: longer input is refused (ValueError), not truncated.
- atlasia/Terjman-* are CC-BY-NC-4.0 (non-commercial).
"""

from __future__ import annotations

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from s2st.backends._mt import (
    GREEDY,
    check_input_length,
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

NAME = "marian"


@register("translator", NAME)
class MarianTranslator:
    def __init__(
        self,
        model: str = "atlasia/Terjman-Large-v2.0",
        source_language: str = "en",
        target_language: str = "ary",
        revision: str | None = None,
        device: str = "mps",
        dtype: str = "float32",
        max_new_tokens: int = 512,
        new_tokens_per_input_token: float = 3.0,
        new_tokens_margin: int = 16,
        max_input_tokens: int = 512,
    ) -> None:
        """
        source_language, target_language: the one pair this checkpoint translates,
            as the pipeline's ISO codes.
        max_new_tokens: the cap. The budget per call is
            new_tokens_per_input_token * input tokens + new_tokens_margin, capped here.
        max_input_tokens: longer input raises ValueError instead of being truncated.
        """
        self._pair = (normalize_code(source_language), normalize_code(target_language))
        self._device = pick_device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        loaded = AutoModelForSeq2SeqLM.from_pretrained(
            model, revision=revision, dtype=pick_dtype(dtype)
        )
        self._model = loaded.to(self._device).eval()
        self._cap = max_new_tokens
        self._ratio = new_tokens_per_input_token
        self._margin = new_tokens_margin
        self._max_input = max_input_tokens

    def translate(self, text: str, source_language: str, target_language: str) -> Translation:
        if (normalize_code(source_language), normalize_code(target_language)) != self._pair:
            raise unsupported_pair(
                NAME, source_language, target_language, f"{self._pair[0]} -> {self._pair[1]} only"
            )
        if is_blank(text):
            return empty_translation(source_language, target_language)

        inputs = self._tokenizer(text.strip(), return_tensors="pt")
        n_tokens = int(inputs["input_ids"].shape[-1])
        check_input_length(NAME, n_tokens, self._max_input)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        budget = token_budget(n_tokens, self._ratio, self._margin, self._cap)
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=budget,
                **GREEDY,
            )
        # The first position is the decoder start token, not generated.
        warn_if_truncated(NAME, int(output_ids.shape[-1]) - 1, budget)
        out = self._tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        return Translation(out, source_language, target_language)
