"""ASR backend: any NeMo ASR checkpoint that works with plain `model.transcribe`.

Covers, by changing `model` (and `checkpoint_filename` for repos that ship a
.nemo file instead of a from_pretrained-compatible layout):

- nvidia/parakeet-tdt-0.6b-v3
- nvidia/parakeet-unified-en-0.6b
- nvidia/nemotron-speech-streaming-en-0.6b
- oruk/orukeet            (checkpoint_filename: orukeet-v0.1.0.nemo)

The Farsi Nemotron checkpoint needs a prompted streaming decode and lives in
nemotron_farsi.py.
"""

from __future__ import annotations

from nemo.collections.asr.models import ASRModel

from s2st.backends._common import UNKNOWN_LANGUAGE, checked_samples, pick_device, text_of
from s2st.registry import register
from s2st.types import Audio, Transcript


def load_nemo_model(model: str, checkpoint_filename: str | None, revision: str | None) -> ASRModel:
    if checkpoint_filename is None:
        return ASRModel.from_pretrained(model_name=model)
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(model, checkpoint_filename, revision=revision)
    return ASRModel.restore_from(path, map_location="cpu")


@register("asr", "nemo")
class NemoASR:
    sample_rate = 16_000

    def __init__(
        self,
        model: str = "nvidia/parakeet-tdt-0.6b-v3",
        checkpoint_filename: str | None = None,
        revision: str | None = None,
        device: str = "auto",
    ) -> None:
        loaded = load_nemo_model(model, checkpoint_filename, revision)
        self._model = loaded.to(pick_device(device)).eval()

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        # None of these checkpoints take a language argument. See nano_parakeet.py.
        samples = checked_samples(audio, self.sample_rate)
        if samples is None:
            return Transcript("", language or UNKNOWN_LANGUAGE)
        results = self._model.transcribe([samples], batch_size=1, verbose=False)
        text = text_of(results[0]) if results else ""
        return Transcript(text, language or UNKNOWN_LANGUAGE)
