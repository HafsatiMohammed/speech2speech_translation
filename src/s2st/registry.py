"""Name -> backend factory, so a model swap is a one-line config change.

Convention: backend ``foo`` lives in ``s2st/backends/foo.py`` and registers
itself on import. The module is imported only when a config asks for it, so a
missing optional dependency (torch, faster-whisper, ...) never breaks the rest.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, Literal

Kind = Literal["asr", "translator", "tts"]

_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {"asr": {}, "translator": {}, "tts": {}}


class UnknownBackendError(LookupError):
    pass


def register(kind: Kind, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Class decorator: ``@register("asr", "fake")``."""

    def decorator(factory: Callable[..., Any]) -> Callable[..., Any]:
        if name in _REGISTRY[kind]:
            raise ValueError(f"{kind} backend {name!r} is already registered")
        _REGISTRY[kind][name] = factory
        return factory

    return decorator


def build(kind: Kind, name: str, **params: Any) -> Any:
    """Instantiate backend ``name`` of the given kind with ``params``."""
    if name not in _REGISTRY[kind]:
        module = f"s2st.backends.{name.replace('-', '_')}"
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name != module:
                # The backend module exists but one of *its* imports is missing.
                raise UnknownBackendError(
                    f"{kind} backend {name!r} needs a package that is not installed: {exc.name}"
                ) from exc
    try:
        factory = _REGISTRY[kind][name]
    except KeyError:
        raise UnknownBackendError(
            f"no {kind} backend named {name!r}. Registered: {available(kind) or 'none'}. "
            f"Expected it in src/s2st/backends/{name.replace('-', '_')}.py"
        ) from None
    return factory(**params)


def available(kind: Kind) -> list[str]:
    return sorted(_REGISTRY[kind])
