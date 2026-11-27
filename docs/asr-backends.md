# ASR backends

Twelve models, nine adapter modules. Several models share an adapter because
they share a library; the model is then a config value, not code.

**Verification status.** Every adapter passes `tests/test_asr_adapters_stubbed.py`,
which replaces the model library with a stand-in. Confirmed on real weights
(macOS, Python 3.12): `faster-whisper`, `mlx-parakeet` and `mlx-whisper` pass the
contract tests. `lightning-whisper-mlx` does not install on Python 3.12. The
CUDA backends have not been run. Call
signatures were checked against the published packages (nano-parakeet 0.2.1,
NeMo 3.0.0, qwen-asr 0.0.6, FunASR 1.4.29, mlx-audio 0.6.8,
lightning-whisper-mlx 0.0.10) and the model cards.

Run them with `scripts/test_backends.sh`. Weights are downloaded into
`.model-cache/` inside the repo (`--where` lists them, `--clean` deletes them).

## Model to config

Put the block under `asr:` in a pipeline config.

| Model | Platform | `name` | `params` | Install extra | Test id |
| --- | --- | --- | --- | --- | --- |
| Parakeet TDT 0.6B v3 | CUDA / CPU | `nano_parakeet` | (defaults) | `nano-parakeet` | `parakeet-tdt` |
| Parakeet TDT 0.6B v3 | Apple Silicon | `mlx_stt` | `model: mlx-community/parakeet-tdt-0.6b-v3`, `pass_language: false` | `mlx-stt` | `mlx-parakeet` |
| Parakeet Unified EN | CUDA / CPU | `nemo` | `model: nvidia/parakeet-unified-en-0.6b` | `nemo` | `parakeet-unified` |
| Nemotron Speech Streaming EN | CUDA / CPU | `nemo` | `model: nvidia/nemotron-speech-streaming-en-0.6b` | `nemo` | `nemotron-en` |
| Nemotron Streaming Farsi | CUDA / CPU | `nemotron_farsi` | (defaults) | `nemo` | `nemotron-farsi` |
| Orukeet | CUDA / CPU | `nemo` | `model: oruk/orukeet`, `checkpoint_filename: orukeet-v0.1.0.nemo` | `nemo` | `orukeet` |
| Faster Whisper | CUDA / CPU | `faster_whisper` | `model: small` | `faster-whisper` | `faster-whisper` |
| Lightning Whisper MLX | Apple Silicon | `lightning_whisper_mlx` | `model: distil-large-v3` | `lightning-whisper-mlx` | `lightning-whisper-mlx` |
| MLX Audio Whisper | Apple Silicon | `mlx_stt` | `model: mlx-community/whisper-large-v3-turbo`, `generate_kwargs: {temperature: 0.0}` | `mlx-stt` | `mlx-whisper` |
| Paraformer | CUDA / CPU | `paraformer` | `model: paraformer-zh` | `paraformer` | `paraformer` |
| Qwen3-ASR (Transformers) | CUDA / CPU / MPS | `qwen3_asr` | `model: Qwen/Qwen3-ASR-0.6B-hf` | `qwen3-asr` | `qwen3-asr-hf` |
| MoulSot v0.3 (AtlasIA, Darija) | Apple Silicon | `mlx_stt` | `model: atlasia/moulsot.v0.3`, `pass_language: false` | `mlx-stt` | `mlx-moulsot` |
| fihrIA-ASR (Darija) | Apple Silicon | `mlx_stt` | `model: fihriaLab/fihrIA-ASR-0.6B` or `-1.7B`, `pass_language: false` | `mlx-stt` | `mlx-fihria` |
| MoulSot v0.3 (AtlasIA, Darija) | CUDA / CPU | `qwen_asr` | `model: atlasia/moulsot.v0.3` | `qwen-asr` | `qwen-moulsot` |
| fihrIA-ASR (Darija) | CUDA / CPU | `qwen_asr` | `model: fihriaLab/fihrIA-ASR-1.7B` or `-0.6B`, `model_language: auto` | `qwen-asr` | `qwen-fihria` |

Ready-made Darija configs for Apple Silicon: `configs/darija_moulsot_mlx.yaml`
and `configs/darija_fihria_mlx.yaml`.

Example:

```yaml
source_language: ary
target_language: en
asr:
  name: qwen_asr
  params:
    model: fihriaLab/fihrIA-ASR-0.6B
    model_language: auto
```

```bash
pip install -e ".[dev,qwen-asr]"
pytest -m slow -k qwen-fihria
```

## Things the adapters had to absorb

**The environments do not all coexist.** `qwen-asr` 0.0.6 pins
`transformers==4.57.6`; native Qwen3-ASR needs `transformers>=5.13`. So
`qwen_asr` and `qwen3_asr` cannot be installed together, and the MLX backends
only install on macOS. Use one virtual environment per incompatible group.
Keep this in mind for M4: it is a concrete reason to run inference workers as
separate processes with their own environments.

**Both Darija models are Qwen3-ASR fine-tunes**, published in the original
Qwen format, which is why they go through `qwen_asr` and not `qwen3_asr`.
Their model cards disagree on the language argument: MoulSot's example forces
`"Arabic"`, fihrIA's says to leave the language unset, because `"Darija"` is
rejected by qwen-asr 0.0.6. The `model_language` parameter covers both:
`request` (default) maps `ar` to `"Arabic"` and falls back to detection for
codes the package does not know, such as `ary`; `auto` never forces.

**Language is handled three different ways.** Whisper takes an ISO code. The
Qwen family takes a name or a code and can detect. Parakeet, Nemotron EN,
Orukeet and Paraformer take nothing. For those, the adapter returns the
language the caller asked for, which is a claim, not a detection: ask an
English-only model for `fr` and you get English text labelled `fr`. Whether a
monolingual backend should reject a language it cannot do is one of the M1 ADR
questions (errors: absorb or propagate).

**Nemotron Farsi is not a plain `transcribe` call.** It needs a prompt
(`fa-IR`) and NeMo's cache-aware streaming step. Read `nemotron_farsi.py`
before M2: the cache state carried from chunk to chunk is the per-session
state a streaming ASR port has to model.

**MLX is not thread-safe across models.** One Metal command queue is shared,
so concurrent MLX inference from two threads aborts the process. Not a
problem for the offline pipeline; a constraint on the M2 concurrency design.

**Lightning Whisper MLX downloads into `./mlx_models/`** in the working
directory, not into the Hugging Face cache. It also pins `tiktoken==0.3.3`,
which has no prebuilt package for Python 3.12 and later, so it needs a
Python 3.11 environment: `PYTHON=python3.11 scripts/test_backends.sh lightning-whisper-mlx`.

**Some MLX Whisper conversions ship without a processor.**
`mlx-community/whisper-large-v3-turbo` has no `preprocessor_config.json`;
mlx-audio loads the weights, warns, and fails on the first call. The adapter
fetches the processor from the matching `openai/whisper-*` repo instead
(override with `processor_repo`).
