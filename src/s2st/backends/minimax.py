"""TTS backend: MiniMax speech T2A v2 (POST {base_url}/v1/t2a_v2), non-streaming.

Request and response follow https://platform.minimax.io/docs/api-reference/speech-t2a-http:
the audio comes back hex-encoded in data.audio, and an API-level failure is
HTTP 200 with base_resp.status_code != 0 (1004 auth, 1002 rate limit, 2013
bad parameters, ...). Both kinds of failure become a RuntimeError with the
code.

The ISO code is mapped to MiniMax's `language_boost` names. A language not in
that list (Darija "ary", for example) is a ValueError, not a silent fallback
to "Arabic" or "auto".

The API key is required and read from the environment variable named by
`api_key_env` (default MINIMAX_API_KEY). Not verified here: it is a paid API
and no key was provided.
"""

from __future__ import annotations

import json
from typing import Any

from s2st.backends._http import api_key_from_env, decode_audio, post_json
from s2st.backends._tts import empty_audio, is_blank, map_language, to_audio
from s2st.registry import register
from s2st.types import Audio

NAME = "minimax"

ISO_TO_BOOST = {
    "zh": "Chinese", "yue": "Chinese,Yue", "en": "English", "ar": "Arabic", "ru": "Russian",
    "es": "Spanish", "fr": "French", "pt": "Portuguese", "de": "German", "tr": "Turkish",
    "nl": "Dutch", "uk": "Ukrainian", "vi": "Vietnamese", "id": "Indonesian", "ja": "Japanese",
    "it": "Italian", "ko": "Korean", "th": "Thai", "pl": "Polish", "ro": "Romanian",
    "el": "Greek", "cs": "Czech", "fi": "Finnish", "hi": "Hindi", "bg": "Bulgarian",
    "da": "Danish", "he": "Hebrew", "ms": "Malay", "fa": "Persian", "sk": "Slovak",
    "sv": "Swedish", "hr": "Croatian", "fil": "Filipino", "tl": "Filipino", "hu": "Hungarian",
    "no": "Norwegian", "nb": "Norwegian", "sl": "Slovenian", "ca": "Catalan", "nn": "Nynorsk",
    "ta": "Tamil", "af": "Afrikaans",
}  # fmt: skip
SAMPLE_RATES = (8000, 16000, 22050, 24000, 32000, 44100)


@register("tts", NAME)
class MiniMaxTTS:
    def __init__(
        self,
        base_url: str = "https://api.minimax.io",
        model: str = "speech-2.8-hd",
        voice: str = "English_Graceful_Lady",
        api_key_env: str = "MINIMAX_API_KEY",
        speed: float = 1.0,
        vol: float = 1.0,
        pitch: int = 0,
        emotion: str | None = None,
        sample_rate: int = 32_000,
        language_boost: bool = True,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 60.0,
    ) -> None:
        """
        voice: a MiniMax voice_id.
        speed [0.5, 2], vol (0, 10], pitch [-12, 12]: MiniMax's ranges, checked here.
        sample_rate: one of 8000, 16000, 22050, 24000, 32000 (MiniMax's default), 44100.
        language_boost: send the mapped language name; False sends nothing
            (the language is still checked against the list).
        """
        if not 0.5 <= speed <= 2.0:
            raise ValueError("minimax: speed must be in [0.5, 2]")
        if not 0 < vol <= 10:
            raise ValueError("minimax: vol must be in (0, 10]")
        if not -12 <= pitch <= 12:
            raise ValueError("minimax: pitch must be in [-12, 12]")
        if sample_rate not in SAMPLE_RATES:
            raise ValueError(f"minimax: sample_rate must be one of {SAMPLE_RATES}")
        self._api_key = api_key_from_env(NAME, api_key_env, required=True)
        self._url = f"{base_url.rstrip('/')}/v1/t2a_v2"
        self.sample_rate = sample_rate
        self._boost = language_boost
        self._timeout = timeout
        voice_setting: dict[str, Any] = {
            "voice_id": voice,
            "speed": speed,
            "vol": vol,
            "pitch": pitch,
        }
        if emotion:
            voice_setting["emotion"] = emotion
        self._payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "output_format": "hex",
            "voice_setting": voice_setting,
            "audio_setting": {"sample_rate": sample_rate, "format": "wav", "channel": 1},
            **(extra_body or {}),
        }

    def synthesize(self, text: str, language: str) -> Audio:
        boost = map_language(NAME, language, ISO_TO_BOOST)
        if is_blank(text):
            return empty_audio(self.sample_rate)
        payload = {**self._payload, "text": text}
        if self._boost:
            payload["language_boost"] = boost
        body, _ = post_json(NAME, self._url, payload, api_key=self._api_key, timeout=self._timeout)
        audio_hex = _audio_hex(body)
        samples = decode_audio(NAME, bytes.fromhex(audio_hex), "wav", self.sample_rate)
        return to_audio(NAME, samples, self.sample_rate)


def _audio_hex(body: bytes) -> str:
    try:
        response = json.loads(body)
    except ValueError:
        raise RuntimeError(f"tts backend {NAME!r}: response is not JSON") from None
    base = response.get("base_resp") or {}
    code = base.get("status_code", 0)
    if code not in (0, None):
        raise RuntimeError(
            f"tts backend {NAME!r}: API error {code}: {base.get('status_msg', '')}"[:300]
        )
    audio = (response.get("data") or {}).get("audio")
    if not audio:
        raise RuntimeError(f"tts backend {NAME!r}: response has no data.audio")
    return audio
