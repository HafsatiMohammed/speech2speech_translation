"""TTS backend: ChatTTS (2Noise/ChatTTS) through the `ChatTTS` package. English and Chinese.

Every stage samples: the speaker embedding, the optional text refinement and
the audio-code GPT. `seed` drives all three: the speaker is drawn once in the
constructor (unless `speaker` gives an embedding), and both generation stages
get it as `manual_seed` on every call, so the same text gives the same audio.

Quirks absorbed here:
- `Chat.load()` downloads into the current working directory by default
  (source="local"). The adapter loads from the Hugging Face cache instead.
  The package checks file hashes, so the model revision cannot be pinned.
- `infer()`'s default parameter objects are shared across calls and mutated
  (with split_text it stores the first sentence's audio as the speaker
  sample), so fresh InferCodeParams / RefineTextParams are built per call.
- Non-streaming `infer()` drops every sample with |x| <= 1e-5 before joining
  the sentences. That shortens digital silence; the adapter cannot undo it.
- Text refinement rewrites the text (adds [uv_break], [laugh], may change
  words). Off by default here, because the input is a translation that should
  be spoken as written.
"""

from __future__ import annotations

import ChatTTS
import torch
from huggingface_hub import constants

from s2st.backends._tts import empty_audio, is_blank, map_language, seed_everything, to_audio
from s2st.registry import register
from s2st.types import Audio

NAME = "chattts"
LANGUAGES = {"en": "en", "zh": "zh"}


@register("tts", NAME)
class ChatTTSBackend:
    sample_rate = 24_000

    def __init__(
        self,
        speaker: str | None = None,
        seed: int = 0,
        refine_text: bool = False,
        prompt: str = "[speed_5]",
        temperature: float = 0.3,
        top_p: float = 0.7,
        top_k: int = 20,
        split_text: bool = True,
        device: str = "auto",
        compile: bool = False,
    ) -> None:
        """
        speaker: a speaker embedding string (from Chat.sample_random_speaker());
            None draws one from `seed`.
        refine_text: run ChatTTS' text refinement (adds pauses and laughs).
        prompt: ChatTTS control tokens for the audio stage, e.g. "[speed_5]".
        device: "auto" (CUDA if present, else CPU; ChatTTS skips MPS), "cpu", "mps", "cuda".
        """
        self._chat = ChatTTS.Chat()
        loaded = self._chat.load(
            source="huggingface",
            custom_path=constants.HF_HUB_CACHE,
            device=None if device == "auto" else torch.device(device),
            compile=compile,
        )
        if not loaded:
            raise RuntimeError("chattts: the models failed to download or load")
        if speaker is None:
            seed_everything(seed)
            speaker = self._chat.sample_random_speaker()
        self._speaker = speaker
        self._seed = seed
        self._refine = refine_text
        self._prompt = prompt
        self._sampling = {"temperature": temperature, "top_P": top_p, "top_K": top_k}
        self._split = split_text

    def synthesize(self, text: str, language: str) -> Audio:
        lang = map_language(NAME, language, LANGUAGES)
        if is_blank(text):
            return empty_audio(self.sample_rate)
        code = ChatTTS.Chat.InferCodeParams(
            spk_emb=self._speaker,
            prompt=self._prompt,
            manual_seed=self._seed,
            show_tqdm=False,
            **self._sampling,
        )
        refine = ChatTTS.Chat.RefineTextParams(manual_seed=self._seed, show_tqdm=False)
        wavs = self._chat.infer(
            text,
            lang=lang,
            skip_refine_text=not self._refine,
            split_text=self._split,
            params_refine_text=refine,
            params_infer_code=code,
        )
        if not len(wavs):
            return empty_audio(self.sample_rate)
        return to_audio(NAME, wavs[0] if len(wavs) == 1 else _join(wavs), self.sample_rate)


def _join(wavs: list) -> object:
    import numpy as np

    return np.concatenate([np.asarray(w).reshape(-1) for w in wavs])
