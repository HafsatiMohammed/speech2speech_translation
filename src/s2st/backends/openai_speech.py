"""TTS backend: any server that implements OpenAI's POST /v1/audio/speech.

OpenAI itself, vLLM-Omni, Kokoro-FastAPI, LocalAI, SGLang Omni, ... They
agree on {model, input, voice, response_format} and differ on everything
else, so extra request fields go in `extra_body`.

The client cannot know what a remote model speaks or at what rate it
produces audio, so both are configuration:
- `sample_rate` must be the rate the server returns (OpenAI: 24000 for pcm).
  A WAV whose header says otherwise is an error, never resampled.
- `languages`: None accepts any language and sends none (OpenAI infers it
  from the text). A mapping {iso code: value} restricts the languages and,
  with `language_field`, sends the mapped value in that request field.

Standard library HTTP (see _http.py): no install extra. The API key is read
from the environment variable named by `api_key_env`; unset means no
Authorization header, which is what a local server wants.
"""

from __future__ import annotations

from typing import Any

from s2st.backends._http import api_key_from_env, decode_audio, post_json
from s2st.backends._tts import empty_audio, is_blank, map_language, to_audio
from s2st.registry import register
from s2st.types import Audio

NAME = "openai_speech"


@register("tts", NAME)
class OpenAISpeechTTS:
    name = NAME
    require_key = False

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini-tts",
        voice: str | None = "alloy",
        api_key_env: str | None = "OPENAI_API_KEY",
        response_format: str = "pcm",
        sample_rate: int = 24_000,
        speed: float | None = None,
        instructions: str | None = None,
        languages: dict[str, str] | None = None,
        language_field: str | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 60.0,
    ) -> None:
        """
        base_url: up to and including /v1; the client appends /audio/speech.
        voice: None leaves the field out (servers that pick the voice themselves).
        response_format: "pcm" (raw 16-bit little-endian mono) or "wav".
        speed, instructions: sent only when set.
        extra_body: merged into every request (e.g. {task_type: CustomVoice}).
        """
        if response_format not in ("pcm", "wav"):
            raise ValueError(f"{self.name}: response_format must be 'pcm' or 'wav'")
        if language_field and not languages:
            raise ValueError(f"{self.name}: language_field needs a languages mapping")
        self._url = f"{base_url.rstrip('/')}/audio/speech"
        self._api_key = api_key_from_env(self.name, api_key_env, self.require_key)
        self._format = response_format
        self.sample_rate = sample_rate
        self._languages = languages
        self._language_field = language_field
        self._timeout = timeout
        self._payload: dict[str, Any] = {"model": model, "response_format": response_format}
        for key, value in (("voice", voice), ("speed", speed), ("instructions", instructions)):
            if value is not None:
                self._payload[key] = value
        self._payload.update(extra_body or {})

    def _language_fields(self, language: str) -> dict[str, Any]:
        if self._languages is None:
            return {}
        value = map_language(self.name, language, self._languages)
        return {self._language_field: value} if self._language_field else {}

    def _request(self, text: str, language: str) -> dict[str, Any]:
        return {**self._payload, "input": text, **self._language_fields(language)}

    def synthesize(self, text: str, language: str) -> Audio:
        payload = self._request(text, language)  # validates the language first
        if is_blank(text):
            return empty_audio(self.sample_rate)
        body, _ = post_json(
            self.name, self._url, payload, api_key=self._api_key, timeout=self._timeout
        )
        samples = decode_audio(self.name, body, self._format, self.sample_rate)
        return to_audio(self.name, samples, self.sample_rate)
