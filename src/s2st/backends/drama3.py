"""TTS backend: Fish Audio Drama-3 (fishaudio/drama-3) served by SGLang Omni.

SGLang Omni exposes Drama-3 on the OpenAI /v1/audio/speech route with its
own fields, so this is openai_speech with that request shape:

- the voice is cloned from `reference_audio` + `reference_text`, sent as
  {"references": [{"data": <base64 file>, "text": ...}]}; there are no named
  voices, and without a reference the model picks one;
- the language is inferred from the text; no language field exists, so any
  language code is accepted;
- raw 16-bit PCM at 44.1 kHz.

The request shape follows the only client we have seen work against SGLang
Omni (huggingface/speech-to-speech): stream=true with stream_format "audio".
The adapter reads that chunked body to the end before returning, so the call
is still one complete request in, one complete Audio out.

Not verified here: SGLang Omni needs a CUDA server.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from s2st.backends.openai_speech import OpenAISpeechTTS
from s2st.registry import register

NAME = "drama3"


@register("tts", NAME)
class Drama3TTS(OpenAISpeechTTS):
    name = NAME

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "fishaudio/drama-3",
        reference_audio: str | None = None,
        reference_text: str | None = None,
        api_key_env: str | None = "DRAMA3_API_KEY",
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 4097,
        seed: int | None = None,
        sample_rate: int = 44_100,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 300.0,
    ) -> None:
        """
        reference_audio, reference_text: give both (voice clone) or neither.
        temperature, top_p, top_k: the official Drama-3 Space settings.
        seed: sent as a sampling field when set (whether SGLang Omni honours it is unverified).
        api_key_env: deliberately not OPENAI_API_KEY, so a local server never receives that key.
        """
        if bool(reference_audio) != bool(reference_text and reference_text.strip()):
            raise ValueError("drama3: give reference_audio and reference_text together")
        references = []
        if reference_audio:
            data = base64.b64encode(Path(reference_audio).expanduser().read_bytes()).decode("ascii")
            references.append({"data": data, "text": reference_text})
        body: dict[str, Any] = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "references": references,
            "stream": True,
            "stream_format": "audio",
        }
        if seed is not None:
            body["seed"] = seed
        super().__init__(
            base_url=base_url,
            model=model,
            voice=None,
            api_key_env=api_key_env,
            response_format="pcm",
            sample_rate=sample_rate,
            extra_body={**body, **(extra_body or {})},
            timeout=timeout,
        )
