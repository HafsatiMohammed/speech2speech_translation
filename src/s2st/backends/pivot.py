"""Translator backend: two translators composed through a pivot language.

    translator:
      name: pivot
      params:
        first:  {name: atlas..., params: {...}}   # source -> pivot
        second: {name: nllb, params: {...}}        # pivot -> target
        pivot_language: en                          # default

Both hops are built with registry.build, so any registered translator can be
a hop, including another pivot. Routing:

- source == pivot: the second hop alone (pivot -> target);
- target == pivot: the first hop alone (source -> pivot);
- otherwise: first hop source -> pivot, then second hop pivot -> target.

The returned Translation reports the caller's source and target languages,
never the pivot. Empty text returns at once and calls neither hop. A hop that
refuses its pair (ValueError) is re-raised as a ValueError naming this backend,
the requested pair and the hop that refused, so the message says which leg
failed. Both hops are loaded in the constructor, even if a given call needs one.
No dependencies of its own: it runs in the environment of the hops.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from s2st import registry
from s2st.backends._mt import empty_translation, is_blank, normalize_code
from s2st.registry import register
from s2st.types import Translation

NAME = "pivot"


def _build_hop(role: str, spec: Mapping[str, Any]) -> tuple[str, Any]:
    if not isinstance(spec, Mapping) or "name" not in spec:
        raise ValueError(
            f"translator backend {NAME!r}: {role!r} must be a mapping with 'name' and "
            f"optionally 'params', got {spec!r}"
        )
    unknown = set(spec) - {"name", "params"}
    if unknown:
        raise ValueError(f"translator backend {NAME!r}: unknown keys in {role!r}: {unknown}")
    return spec["name"], registry.build("translator", spec["name"], **(spec.get("params") or {}))


@register("translator", NAME)
class PivotTranslator:
    def __init__(
        self,
        first: Mapping[str, Any],
        second: Mapping[str, Any],
        pivot_language: str = "en",
    ) -> None:
        """
        first: {name, params} of the translator for source -> pivot.
        second: {name, params} of the translator for pivot -> target.
        pivot_language: the ISO code both hops share.
        """
        self.pivot_language = pivot_language
        self._first_name, self._first = _build_hop("first", first)
        self._second_name, self._second = _build_hop("second", second)

    def route(self, source_language: str, target_language: str) -> list[tuple[str, str, str]]:
        """The hops a call makes, as (hop name, source, target)."""
        pivot = normalize_code(self.pivot_language)
        if normalize_code(source_language) == pivot:
            return [("second", self.pivot_language, target_language)]
        if normalize_code(target_language) == pivot:
            return [("first", source_language, self.pivot_language)]
        return [
            ("first", source_language, self.pivot_language),
            ("second", self.pivot_language, target_language),
        ]

    def translate(self, text: str, source_language: str, target_language: str) -> Translation:
        if is_blank(text):
            return empty_translation(source_language, target_language)
        out = text
        for hop, src, tgt in self.route(source_language, target_language):
            backend = self._first if hop == "first" else self._second
            name = self._first_name if hop == "first" else self._second_name
            try:
                out = backend.translate(out, src, tgt).text
            except ValueError as exc:
                raise ValueError(
                    f"translator backend {NAME!r} cannot translate {source_language!r} -> "
                    f"{target_language!r} via {self.pivot_language!r}: the {hop} hop "
                    f"({name}, {src!r} -> {tgt!r}) refused: {exc}"
                ) from exc
            if is_blank(out):
                break  # nothing left to translate
        return Translation("" if is_blank(out) else out, source_language, target_language)
