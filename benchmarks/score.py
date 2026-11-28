"""Quality metrics, computed from the raw results files (never during the timed runs).

Normalizer (stated in the report): Whisper's text normalizers, as shipped in
transformers.models.whisper.english_normalizer:
  - en: EnglishTextNormalizer with Whisper's English spelling map (normalizer.json from
    openai/whisper-large-v3-turbo);
  - every other language: BasicTextNormalizer (lower-case, drop bracketed text and
    punctuation/symbols, collapse whitespace).
WER for space-delimited languages; CER for ja, zh and ary, on the normalized text with all
whitespace removed (so tokenization differences between ASR outputs do not count).
Corpus level: total edits / total reference length over the items (jiwer on the list).
chrF: sacrebleu corpus chrF (chrF2, default char order 6, word order 0), on raw text.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from benchmarks.common import CACHE, CER_LANGS

NORMALIZER = (
    "Whisper normalizers (transformers.models.whisper.english_normalizer): "
    "EnglishTextNormalizer + Whisper spelling map for en, BasicTextNormalizer otherwise"
)


@lru_cache(maxsize=1)
def _normalizers():
    from transformers.models.whisper.english_normalizer import (
        BasicTextNormalizer,
        EnglishTextNormalizer,
    )

    maps = sorted(Path(CACHE).glob("models--openai--whisper-*/snapshots/*/normalizer.json"))
    spelling = json.loads(maps[0].read_text()) if maps else {}
    return EnglishTextNormalizer(spelling), BasicTextNormalizer()


def normalize(text: str, lang: str) -> str:
    en, basic = _normalizers()
    out = en(text or "") if lang == "en" else basic(text or "")
    if lang in CER_LANGS:
        out = "".join(out.split())
    return " ".join(out.split())


def error_rate(refs: list[str], hyps: list[str], lang: str) -> dict:
    """Corpus WER or CER (in %) after normalization; empty references are dropped."""
    import jiwer

    pairs = [(normalize(r, lang), normalize(h, lang)) for r, h in zip(refs, hyps, strict=True)]
    pairs = [(r, h) for r, h in pairs if r]
    if not pairs:
        return {"metric": "cer" if lang in CER_LANGS else "wer", "value": None, "n": 0}
    r, h = [p[0] for p in pairs], [p[1] for p in pairs]
    if lang in CER_LANGS:
        value = jiwer.cer(r, h)
        metric = "cer"
    else:
        value = jiwer.wer(r, h)
        metric = "wer"
    return {"metric": metric, "value": 100 * value, "n": len(pairs)}


def chrf(refs: list[str], hyps: list[str]) -> float:
    import sacrebleu

    return sacrebleu.corpus_chrf([h or "" for h in hyps], [list(refs)]).score
