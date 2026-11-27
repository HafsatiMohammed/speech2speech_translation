"""Blocking JSON-over-HTTP for the TTS clients. Standard library only, so no install extra.

One POST, one complete response body, a timeout on every request. Every
failure becomes a RuntimeError that names the backend; HTTP failures also
carry the status code. The API key is read from an environment variable whose
name is configurable, is sent only as a header, and is scrubbed from any error
text (a server could echo it back). It is never logged or written anywhere.
"""

from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import soundfile as sf

MAX_ERROR_BODY = 300  # characters of an error response kept in the exception


def api_key_from_env(backend: str, env_var: str | None, required: bool) -> str | None:
    """The key in $env_var, or None. A missing required key fails at construction."""
    if not env_var:
        if required:
            raise ValueError(f"tts backend {backend!r} needs api_key_env (the variable's name)")
        return None
    key = os.environ.get(env_var) or None
    if key is None and required:
        raise ValueError(f"tts backend {backend!r}: environment variable {env_var} is not set")
    return key


def post_json(
    backend: str,
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None,
    timeout: float,
) -> tuple[bytes, str]:
    """POST `payload` as JSON; return (body, content type without parameters)."""
    if not timeout or timeout <= 0:
        raise ValueError(f"tts backend {backend!r}: timeout must be > 0, got {timeout!r}")
    headers = {"Content-Type": "application/json", "Accept": "*/*"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            content_type = response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        detail = _scrub(exc.read().decode("utf-8", "replace"), api_key)
        raise RuntimeError(
            f"tts backend {backend!r}: HTTP {exc.code} from {url}: {detail[:MAX_ERROR_BODY]}"
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = _scrub(str(getattr(exc, "reason", exc)), api_key)
        raise RuntimeError(f"tts backend {backend!r}: no response from {url}: {reason}") from None
    return body, content_type.partition(";")[0].strip().lower()


def _scrub(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text


def decode_audio(backend: str, body: bytes, response_format: str, sample_rate: int) -> np.ndarray:
    """Raw little-endian int16 PCM, or a WAV/FLAC file, -> float32 samples (any channel count).

    A container that declares another rate than `sample_rate` is an error: the
    backend's rate is fixed at construction and backends never resample.
    """
    if response_format == "pcm":
        if len(body) % 2:
            raise RuntimeError(f"tts backend {backend!r}: odd-length int16 PCM ({len(body)} bytes)")
        return np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.0
    try:
        samples, rate = sf.read(io.BytesIO(body), dtype="float32", always_2d=False)
    except Exception as exc:  # soundfile raises its own error types
        raise RuntimeError(
            f"tts backend {backend!r}: cannot decode {response_format}: {exc}"
        ) from None
    if rate != sample_rate:
        raise RuntimeError(
            f"tts backend {backend!r}: server sent {rate} Hz audio, configured for"
            f" {sample_rate} Hz; set sample_rate to the server's rate"
        )
    return samples
