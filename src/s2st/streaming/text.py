"""Word units for languages with and without spaces.

Commitment works on units: words where the script separates them by spaces,
characters where it does not (Chinese, Japanese, Thai, ...). Agreement on a
whole unspaced sentence as one "word" would never commit anything early.
"""

from __future__ import annotations

import re

UNSPACED = frozenset({"zh", "ja", "yue", "th", "lo", "km", "my", "bo", "wuu"})
_CJK_PUNCT = "。、，！？；：…「」『』（）"
_SENTENCE_END = re.compile(r"[.!?。！？…]+[\"'”»)」』]*$")
_CLAUSE_END = re.compile(r"[,;:，、；：]+[\"'”»)」』]*$")


def base_language(language: str | None) -> str:
    return (language or "").strip().lower().replace("_", "-").split("-")[0]


def is_unspaced(language: str | None) -> bool:
    return base_language(language) in UNSPACED


def split_units(text: str, language: str | None) -> list[str]:
    """'Hello, world.' -> ['Hello,', 'world.'];  '你好。世界' -> ['你', '好。', '世', '界']."""
    if not is_unspaced(language):
        return text.split()
    units: list[str] = []
    for chunk in text.split():
        for ch in chunk:
            if units and (ch in _CJK_PUNCT or not ch.strip() or ch in ".,!?;:"):
                units[-1] += ch  # punctuation sticks to the preceding unit
            else:
                units.append(ch)
    return units


def join_units(units: list[str] | tuple[str, ...], language: str | None) -> str:
    return ("" if is_unspaced(language) else " ").join(units)


def ends_sentence(unit: str) -> bool:
    return bool(_SENTENCE_END.search(unit))


def ends_clause(unit: str) -> bool:
    return bool(_CLAUSE_END.search(unit))
