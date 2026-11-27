"""Helpers shared by the real translator adapters. Not a backend (leading underscore).

Every adapter follows the same rules, and they live here so they are written once:

- blank text never reaches a model (`is_blank`, `empty_translation`);
- the pipeline's ISO 639-1/3 code is mapped to what the model wants, and an
  unsupported language or pair is a ValueError that names the backend, the
  requested pair and what is supported (`unsupported_pair`);
- the output budget grows with the input and is capped (`token_budget`), hitting it
  is logged (`warn_if_truncated`), and an input too long for the model is refused
  rather than truncated (`check_input_length`);
- decoding is greedy (`GREEDY`);
- an LLM's answer is cut down to the translation alone (`clean_llm_output`).

Heavy libraries (torch) are imported inside the functions that need them.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable
from typing import Any

from s2st.backends._tts import is_blank, normalize_code
from s2st.types import Translation

__all__ = [
    "GREEDY",
    "warn_if_truncated",
    "check_input_length",
    "clean_llm_output",
    "empty_translation",
    "is_blank",
    "normalize_code",
    "pick_device",
    "pick_dtype",
    "token_budget",
    "unsupported_pair",
]

GREEDY: dict[str, Any] = {
    "do_sample": False,
    "num_beams": 1,
    # Unset the sampling knobs a checkpoint's generation_config may carry, so
    # Transformers does not warn that they are ignored under greedy decoding.
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "max_length": None,  # max_new_tokens is the only length limit (see token_budget)
}
"""generate() kwargs for greedy decoding. Overrides any checkpoint default (beams, sampling)."""


def empty_translation(source_language: str, target_language: str) -> Translation:
    return Translation("", source_language, target_language)


def unsupported_pair(backend: str, source: str, target: str, supported: str) -> ValueError:
    """The error every adapter raises for a language or pair it cannot do. Raise the result."""
    return ValueError(
        f"translator backend {backend!r} does not support {source!r} -> {target!r}; "
        f"supported: {supported}"
    )


def describe_codes(codes: Iterable[str], limit: int = 40) -> str:
    codes = sorted(set(codes))
    shown = ", ".join(codes[:limit])
    more = f", ... ({len(codes)} languages, any pair)" if len(codes) > limit else " (any pair)"
    return shown + more


def token_budget(n_input_tokens: int, ratio: float, margin: int, cap: int) -> int:
    """max_new_tokens for an input of `n_input_tokens` source tokens: ratio*n + margin, capped."""
    return max(1, min(cap, math.ceil(ratio * n_input_tokens) + margin))


logger = logging.getLogger("s2st.translator")


def warn_if_truncated(backend: str, n_new_tokens: int, budget: int) -> None:
    """Log when generation stopped at the token budget: the translation is probably cut off.

    The Translation type has no field to say so, so this is only a log line.
    """
    if n_new_tokens >= budget:
        logger.warning(
            "translator backend %r stopped at max_new_tokens=%d: the translation may be "
            "truncated (raise new_tokens_per_input_token or max_new_tokens)",
            backend,
            budget,
        )


def check_input_length(backend: str, n_tokens: int, max_input_tokens: int) -> None:
    """Refuse an input the model cannot take whole. Never truncate silently."""
    if n_tokens > max_input_tokens:
        raise ValueError(
            f"translator backend {backend!r}: input is {n_tokens} tokens, more than "
            f"max_input_tokens={max_input_tokens}. Split the text before translating it."
        )


def pick_device(device: str) -> str:
    """Resolve "auto" to cuda, then mps, then cpu. Anything else is returned as is."""
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps is not None and mps.is_available() else "cpu"


def pick_dtype(dtype: str) -> Any:
    """'float16' -> torch.float16. The adapters choose their own default name."""
    import torch

    return getattr(torch, dtype)


# --- LLM output cleaning ----------------------------------------------------------------------
# Each rule below is one regular expression or one check, and each has a stand-in test in
# tests/test_translator_adapters_stubbed.py (TestCleaning). Add a rule only with its test.

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_CHAT_MARKERS = re.compile(
    r"<\|[^|>]{1,40}\|>"  # <|im_end|>, <|endoftext|>
    r"|<｜[^｜]{1,40}｜>"  # Hunyuan: <｜hy_Assistant｜>
    r"|</?(?:start_of_turn|end_of_turn|eos|bos|pad|s)>(?:model|user)?"  # Gemma, Marian
)
_PREFACE_LINE = re.compile(
    r"^[^\n]{0,80}(?:translat|traduc|ترجم|翻訳|翻译)[^\n]{0,80}[:：]\s*\n", re.IGNORECASE
)
_NOTE_LINE = re.compile(
    r"\n\s*\(?\s*(?:note|notes|explanation|remarque|ملاحظة|注)\s*[:：].*\Z",
    re.IGNORECASE | re.DOTALL,
)
_GENERIC_LABELS = ("translation", "traduction", "الترجمة", "ترجمة", "翻訳", "翻译", "译文")
_QUOTE_PAIRS = ('""', "“”", "«»", "「」", "『』", "''", "‘’")


def clean_llm_output(text: str, source_text: str, labels: Iterable[str] = ()) -> str:
    """Reduce an LLM's answer to the translation alone.

    `labels` are extra names that may prefix the answer as "<label>: ...",
    typically the target language's names ("English", "الدارجة").
    Rules, in order:
      1. drop <think>...</think> blocks; if only a closing </think> is left
         (the opening tag was in the prompt), keep what follows it;
      2. drop chat-template markers that survived decoding;
      3. if the source has no blank line, keep only the first paragraph
         (models append explanations after a blank line);
      4. drop a trailing "Note: ..." line and everything after it;
      5. drop a first line that announces the translation ("Here is the translation:");
      6. drop a leading "<label>:" ("Translation:", "English:");
      7. unwrap quotes around the whole answer when the source was not quoted.
    """
    out = _THINK_BLOCK.sub("", text)
    if "</think>" in out:
        out = out.rsplit("</think>", 1)[1]
    out = _CHAT_MARKERS.sub("", out).strip()

    if "\n\n" not in source_text.strip() and "\n\n" in out:
        out = out.split("\n\n", 1)[0].strip()
    out = _NOTE_LINE.sub("", out).strip()
    if "\n" in out:
        out = _PREFACE_LINE.sub("", out, count=1).strip()

    names = [n for n in (*_GENERIC_LABELS, *labels) if n]
    label = re.compile(
        r"^\**(?:" + "|".join(re.escape(n) for n in names) + r")\**\s*[:：]\s*\**\s*",
        re.IGNORECASE,
    )
    out = label.sub("", out, count=1).strip()

    src = source_text.strip()
    for pair in _QUOTE_PAIRS:
        opening, closing = pair[0], pair[1]
        if (
            len(out) >= 2
            and out[0] == opening
            and out[-1] == closing
            and not (src.startswith(opening) and src.endswith(closing))
        ):
            out = out[1:-1].strip()
            break
    return out
