"""ASR backend: Nemotron streaming Farsi (mehdi-hf/nemotron-asr-streaming-farsi).

Needs NeMo >= 3.0 and Python >= 3.11.

This checkpoint is prompt-conditioned and was trained with one prompt (fa-IR).
`model.transcribe` builds a dataloader that does not carry that prompt
reliably, so the audio goes through NeMo's cache-aware streaming step instead,
chunk by chunk, with the prompt set explicitly. The call sequence follows the
handler in huggingface/speech-to-speech (Apache-2.0).

It is still an offline adapter: the whole utterance is fed before any text is
returned. It is also a preview of M2, because the loop below is what a real
streaming ASR port has to expose: per-session cache state carried from one
chunk to the next.
"""

from __future__ import annotations

import torch
from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer
from omegaconf import OmegaConf

from s2st.backends._common import checked_samples, pick_device, text_of
from s2st.backends.nemo import load_nemo_model
from s2st.registry import register
from s2st.types import Audio, Transcript


@register("asr", "nemotron_farsi")
class NemotronFarsiASR:
    sample_rate = 16_000

    def __init__(
        self,
        model: str = "mehdi-hf/nemotron-asr-streaming-farsi",
        checkpoint_filename: str = "nemotron-asr-streaming-farsi.nemo",
        revision: str | None = None,
        device: str = "auto",
        prompt: str = "fa-IR",
        att_context_size: tuple[int, int] = (56, 13),
    ) -> None:
        loaded = load_nemo_model(model, checkpoint_filename, revision)
        self._model = loaded.to(pick_device(device)).to(dtype=torch.float32).eval()
        self._model.encoder.set_default_att_context_size(list(att_context_size))
        self._model.change_decoding_strategy(
            OmegaConf.structured(RNNTDecodingConfig(fused_batch_size=-1))
        )
        self._prompt = prompt
        self._model.set_inference_prompt(prompt)

    def transcribe(self, audio: Audio, language: str | None = None) -> Transcript:
        samples = checked_samples(audio, self.sample_rate)
        reported = language or self._prompt.split("-")[0]
        if samples is None:
            return Transcript("", reported)

        model = self._model
        model.set_inference_prompt(self._prompt)
        buffer = CacheAwareStreamingAudioBuffer(
            model=model, online_normalization=False, pad_and_drop_preencoded=False
        )
        buffer.append_audio(samples, stream_id=-1)
        cache = model.encoder.get_initial_cache_state(batch_size=1)
        hypotheses, prediction, text = None, None, ""
        with torch.inference_mode():
            for step, (chunk, length) in enumerate(buffer):
                drop = 0 if step == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded
                prediction, texts, *cache, hypotheses = model.conformer_stream_step(
                    processed_signal=chunk,
                    processed_signal_length=length,
                    cache_last_channel=cache[0],
                    cache_last_time=cache[1],
                    cache_last_channel_len=cache[2],
                    keep_all_outputs=buffer.is_buffer_empty(),
                    previous_hypotheses=hypotheses,
                    previous_pred_out=prediction,
                    drop_extra_pre_encoded=drop,
                    return_transcription=True,
                )
                if texts:
                    text = text_of(texts[0])
        return Transcript(text, reported)
