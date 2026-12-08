# Speech-to-speech translation, with Moroccan Darija on both ends

Real-time, fully local speech-to-speech translation (S2ST). You speak in one
language and hear the translation in another, usually while you are still
talking. It runs on a laptop (developed and measured on Apple Silicon), with
no cloud calls.

The pipeline is a **cascade**: speech recognition (ASR), then machine
translation (MT), then speech synthesis (TTS). Every stage is a pluggable
backend chosen in a YAML config, so changing a model is a one-line edit.
More than 30 open models are integrated and benchmarked (list below).

## Moroccan Darija, in both directions

Most speech translation systems treat Moroccan Arabic (Darija, ISO 639-3 `ary`)
as Modern Standard Arabic, or leave it out. Here it is a first-class language,
**as a source and as a target**:

- **Darija → X**: Darija speech is transcribed by Darija-specific ASR models
  (fihrIA-ASR, MoulSot) and translated with Darija-aware models (Atlas-Chat,
  NLLB `ary_Arab`), directly or through a pivot language.
- **X → Darija**: text is translated into Darija (Terjman, Atlas-Chat) and
  spoken by TTS models that support Darija (OmniVoice in `ary`, Habibi-TTS
  with the `MAR` dialect), cloning a reference Moroccan voice.

Darija is written in Arabic script throughout, and code-switching with
French (common in real Moroccan speech, e.g. *"التلفون ديالي طاح وتهرس لي l'écran"*)
is kept as is.

Validated pipelines exist for **72 directions** between 9 languages:
Darija (`ary`), English, French, Spanish, Italian, Portuguese, Russian,
Japanese and Chinese. Each pair has a pipeline in `configs/recommended/`,
picked by the benchmark (see [Benchmarks](#benchmarks)).

> **Coming soon: our own Moroccan TTS model.** We are developing a
> Darija TTS model of our own. It will be added here as a regular backend
> once it is released. Until then, Darija speech is produced by OmniVoice
> and Habibi-TTS.

## Features

- **Live interpreter (streaming).** Microphone in, translated speech out,
  while you talk. Partial text is shown as provisional and becomes final once
  it is stable. Text that has been committed or spoken is never revised or
  repeated.
- **Desktop app** (PySide6). Pick the languages and press Start. It shows the
  live transcript and translation, latency profiles (Fast / Balanced /
  Quality), every latency setting, queue depths and a log of commit decisions.
- **Offline mode.** Translate an audio file into an audio file
  (`s2st run in.wav out.wav`).
- **Pluggable backends.** About 30 adapters behind three interfaces (ASR,
  Translator, TTS). Backends are imported lazily from a registry, and each one
  has its own install extra.
- **Simultaneous translation policies.** LocalAgreement-n, endpointing and a
  hybrid for ASR. Clause boundaries, target stability, deadlines and wait-k
  for translation. Phrase cutting for TTS.
- **Speculative turns.** Optional: at pauses, the end of the sentence is
  translated and synthesized ahead of time. [Smart Turn v3](https://huggingface.co/pipecat-ai/smart-turn-v3)
  decides whether the speaker has finished.
- **Voice activity detection** with [Silero VAD](https://github.com/snakers4/silero-vad)
  (ONNX) and automatic gain control.
- **Pivot translation.** Two translators are chained through a pivot language
  (usually English) when no single model covers a pair well, for example
  Darija ↔ Japanese.
- **Voice cloning** for Darija output, from a short reference recording
  (`sample.wav`).
- **Benchmark harness.** ASR (WER/CER), MT (chrF, COMET), TTS round trip,
  end-to-end latency, real-time factor and memory, plus "break-it" runs on
  silence, noise, music, very long input and an undeclared language.
- **Observability.** One span per stage, events as JSON lines, and a
  latency / RTF / queue summary at the end of each session.
- **Real-time simulator.** Replay a WAV file at real-time speed through the
  streaming pipeline, so latency can be measured without a microphone.
- **Fake backends** for development and CI: the full pipeline runs with no
  model downloads.

## Architecture

### Offline cascade

```mermaid
flowchart LR
    wav[audio file] --> R[resample] --> A[ASR port] --> T[Translator port] --> S[TTS port] --> out[audio file]
    cfg[(YAML config)] -.-> reg[registry] -.-> A & T & S
    A & T & S -.-> tr[Trace: one span per stage]
```

The pipeline depends only on three interfaces (`src/s2st/ports.py`). A YAML
config names a backend for each stage. The registry imports the matching
module only when it is needed, so a missing optional library affects only the
backend that uses it.

### Streaming pipeline

```mermaid
flowchart LR
    MIC[Microphone or<br/>WAV simulator] -- AudioQueue --> VAD[VAD worker<br/>AGC + Silero]
    VAD -- SpeechFrameQueue --> ASR[ASR worker<br/>rolling window +<br/>LocalAgreement]
    ASR -- TranscriptQueue --> MT[Translation worker<br/>retranslate + commit]
    MT -- TranslationQueue --> TTS[TTS worker<br/>phrases, catch-up]
    TTS -- PlaybackQueue --> PB[Playback worker] --> OUT[Output device]
    ASR & MT & TTS & PB -. events .-> GUI[GUI / CLI / telemetry]
```

- **One thread per stage**, connected by FIFO queues that report their depth
  and the age of their oldest item. Messages are immutable and carry sequence
  numbers.
- **Policies are kept apart from workers.** The decisions (when to run ASR,
  when words become final, when a translation is committed, how text is cut
  into phrases) are pure functions with their own unit tests.
- **Only committed text is spoken.** Grey text in the UI is provisional.
  White text is final and is never changed.
- **Catch-up.** When the translation takes longer to say than the original,
  playback speeds up slightly (up to 1.25×) to keep the delay from growing.
- **Speculative turns** are a memo cache on the commit path. Speculative
  results stop at TTS and are only played if the real commit asks for the
  same input, so nothing has to be taken back.

The full design, including a sequence diagram, the trade-offs of each policy
and what went wrong on real input, is in
[docs/streaming_design.md](docs/streaming_design.md). Each design decision has
a short record in [docs/adr/](docs/adr/).

### Repository layout

| Path | Role |
| --- | --- |
| `src/s2st/ports.py` | The three interfaces the pipeline depends on |
| `src/s2st/registry.py` | Backend name → factory, imported lazily |
| `src/s2st/backends/` | One adapter module per model library, plus fakes |
| `src/s2st/pipeline.py` | Offline cascade |
| `src/s2st/streaming/` | Streaming pipeline: messages, queues, VAD, policies, workers, session, engine |
| `src/s2st/gui/` | PySide6 desktop app |
| `src/s2st/timing.py` | Spans: every latency number goes through here |
| `configs/recommended/` | The selected pipeline for each of the 72 directions |
| `configs/` | Example and Darija-specific configs |
| `benchmarks/` | Benchmark harness, break-it runs, streaming benchmark |
| `tests/` | Contract tests, stand-in adapter tests, streaming and GUI tests |
| `docs/` | Roadmap, design notes, ADRs, per-stage backend notes |

## Integrated models

Each model is selected by its `name` (the adapter) and `params` in a config.
Details for every model (parameters, install notes, licences, known issues)
are in [docs/asr-backends.md](docs/asr-backends.md),
[docs/translator-backends.md](docs/translator-backends.md) and
[docs/tts-backends.md](docs/tts-backends.md).
🇲🇦 marks models that handle Moroccan Darija.

### Speech recognition (ASR)

| Model | Adapter | Platform | Link |
| --- | --- | --- | --- |
| 🇲🇦 fihrIA-ASR 0.6B / 1.7B (Darija) | `mlx_stt`, `qwen_asr` | Apple Silicon / CUDA / CPU | [fihriaLab/fihrIA-ASR-0.6B](https://huggingface.co/fihriaLab/fihrIA-ASR-0.6B) · [1.7B](https://huggingface.co/fihriaLab/fihrIA-ASR-1.7B) |
| 🇲🇦 MoulSot v0.3 (AtlasIA, Darija) | `mlx_stt`, `qwen_asr` | Apple Silicon / CUDA / CPU | [atlasia/moulsot.v0.3](https://huggingface.co/atlasia/moulsot.v0.3) |
| Parakeet TDT 0.6B v3 | `nano_parakeet`, `mlx_stt` | CUDA / CPU / Apple Silicon | [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) · [MLX](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3) |
| Parakeet Unified EN 0.6B | `nemo` | CUDA / CPU | [nvidia/parakeet-unified-en-0.6b](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) |
| Nemotron Speech Streaming EN 0.6B | `nemo` | CUDA / CPU | [nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) |
| Nemotron Streaming Farsi | `nemotron_farsi` | CUDA / CPU | [mehdi-hf/nemotron-asr-streaming-farsi](https://huggingface.co/mehdi-hf/nemotron-asr-streaming-farsi) |
| Orukeet | `nemo` | CUDA / CPU | [oruk/orukeet](https://huggingface.co/oruk/orukeet) |
| Whisper (faster-whisper) | `faster_whisper` | CUDA / CPU | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) |
| Whisper large-v3-turbo (MLX) | `mlx_stt` | Apple Silicon | [mlx-community/whisper-large-v3-turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo) |
| Lightning Whisper MLX | `lightning_whisper_mlx` | Apple Silicon | [mustafaaljadery/lightning-whisper-mlx](https://github.com/mustafaaljadery/lightning-whisper-mlx) |
| Paraformer (zh) | `paraformer` | CUDA / CPU | [modelscope/FunASR](https://github.com/modelscope/FunASR) |
| Qwen3-ASR 0.6B | `qwen3_asr` | CUDA / CPU / MPS | [Qwen/Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) |

### Machine translation (MT)

| Model | Adapter | Directions | Link |
| --- | --- | --- | --- |
| 🇲🇦 Atlas-Chat 2B / 9B (MBZUAI-Paris) | `prompted_lm` | Darija ↔ en, fr, ar | [MBZUAI-Paris/Atlas-Chat-2B](https://huggingface.co/MBZUAI-Paris/Atlas-Chat-2B) · [9B](https://huggingface.co/MBZUAI-Paris/Atlas-Chat-9B) |
| 🇲🇦 Terjman-Large v2.0 (AtlasIA) | `marian` | en → Darija | [atlasia/Terjman-Large-v2.0](https://huggingface.co/atlasia/Terjman-Large-v2.0) |
| 🇲🇦 NLLB-200 (600M / 1.3B / 3.3B) | `nllb` | 200+ languages, including `ary_Arab` | [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) · [3.3B](https://huggingface.co/facebook/nllb-200-3.3B) |
| Hy-MT3 1.8B (Tencent) | `prompted_lm` | 99 languages | [tencent/Hy-MT3-1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B) |
| TranslateGemma 4B | `translategemma` | ~500 language codes | [google/translategemma-4b-it](https://huggingface.co/google/translategemma-4b-it) |
| Pivot (any two of the above) | `pivot` | whatever the two hops cover | built in |

### Speech synthesis (TTS)

| Model | Adapter | Languages | Link |
| --- | --- | --- | --- |
| 🇲🇦 OmniVoice (k2-fsa), voice cloning | `omnivoice` | multilingual, including `ary` | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) |
| 🇲🇦 Habibi-TTS (Specialized MAR / Unified) | `habibi` | Arabic dialects, including Moroccan | [SWivid/Habibi-TTS](https://huggingface.co/SWivid/Habibi-TTS) |
| 🇲🇦 *Our Moroccan TTS model* | — | Darija | **in development, coming soon** |
| Kokoro-82M | `kokoro` | en, fr, es, it, pt, ja, zh | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) |
| KittenTTS mini 0.8 / 2 mini | `kittentts` | en; multilingual (2 mini) | [KittenML/KittenTTS](https://github.com/KittenML/KittenTTS) |
| Pocket TTS (Kyutai) | `pocket_tts` | en, fr, de, es, it, pt, nl | [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) |
| MMS-TTS (Meta) | `mms_tts` | 1,100+ languages | [facebook/mms-tts](https://huggingface.co/facebook/mms-tts) |
| Qwen3-TTS 1.7B CustomVoice (MLX) | `mlx_tts` | multilingual | [Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) |
| Phonon 31M EN (Gradium) | `phonon` | en | [gradium/phonon-31m-en](https://huggingface.co/gradium/phonon-31m-en) |
| ChatTTS | `chattts` | en, zh | [2noise/ChatTTS](https://github.com/2noise/ChatTTS) |
| Irodori-TTS v4.1 Small | `irodori_tts` | ja | [Aratako/Irodori-TTS-v4.1-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF) |
| Fish Audio Drama-3 (via SGLang Omni) | `drama3` | multilingual | [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3) |
| Any OpenAI-compatible `/v1/audio/speech` server | `openai_speech` | depends on the server | — |
| MiniMax Speech T2A v2 (API) | `minimax` | multilingual | commercial API |

### Streaming helpers

| Model | Role | Link |
| --- | --- | --- |
| Silero VAD (ONNX) | voice activity detection | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) |
| Smart Turn v3.2 (ONNX) | end-of-turn detection for speculative turns | [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) |

Apple Silicon models run through [mlx-audio](https://github.com/Blaizzy/mlx-audio).

**Licences.** Several weights are non-commercial (NLLB, Terjman, MMS-TTS,
ChatTTS, OmniVoice, Habibi Unified) or come with their own terms (Gemma Terms
of Use for TranslateGemma and Atlas-Chat). Check each model card before any
commercial use. The backend docs list the details.

## Installation

Requirements: Python 3.11 or later (3.12 recommended). The recommended
pipelines use MLX, so they need a Mac with Apple Silicon. Other backends run
on CUDA or CPU.

```bash
git clone https://github.com/HafsatiMohammed/speech2speech_translation.git
cd speech2speech_translation
python3.12 -m venv .venv && source .venv/bin/activate
make install          # core + dev tools
make test             # contract, pipeline, streaming and GUI tests: no model needed
make selftest         # runs the cascade on synthetic audio with fake backends
```

Then add the extras for the backends you want. Each backend has its own
extra. Some libraries pin incompatible versions of each other, so use one
virtual environment per incompatible group:

The simplest route on Apple Silicon is the script that builds the
benchmark environments. It installs every verified backend, which is what
the recommended pipelines and the app use:

```bash
benchmarks/envs.sh          # builds .venvs/bench (all verified backends) and .venvs/bench-habibi
.venvs/bench/bin/pip install -e ".[gui]"
source .venvs/bench/bin/activate
```

Or install only what you need:

```bash
pip install -e ".[mlx-stt,prompted-lm,marian,omnivoice,phonon,gui]"   # e.g. Darija <-> English
python3.12 -m venv .venvs/habibi && .venvs/habibi/bin/pip install -e ".[dev,habibi]"  # Habibi pins torch 2.8
```

Model weights are downloaded from Hugging Face on first use. To keep them
inside the project:

```bash
export HF_HUB_CACHE=$PWD/.model-cache/huggingface
```

TranslateGemma, FLORES+ and some voice-cloning weights are gated: accept their
terms on Hugging Face and log in with `hf auth login`.

## Usage

### Desktop app

```bash
s2st gui                  # real models, pairs from configs/recommended/
s2st gui --simulation     # fake models: no downloads, for trying the UI
```

Pick the source and target languages (for example *Darija → English*), press
**Start** and speak. Press **Stop** to finish translating what was said, or
press it again to abort. **Use headphones**: there is no echo cancellation
yet, so without them the microphone picks up the translation.

### Live translation from the command line

```bash
# Microphone → speakers, Darija to French
s2st stream --config configs/recommended/ary-fr.yaml

# Replay a file at real-time speed and save what the listener would hear
s2st stream --config configs/recommended/en-ary.yaml --input talk.wav --output heard.wav

# Latency profile, setting overrides, speculative turns, logs
s2st stream --config configs/recommended/en-fr.yaml --profile fast \
    --set asr.agreement=3 --speculate --events events.jsonl --summary summary.json

s2st stream --list-devices
```

### Offline: file to file

```bash
s2st run darija.wav english.wav --config configs/recommended/ary-en.yaml
s2st run english.wav darija.wav --config configs/recommended/en-ary.yaml
```

### Writing your own pipeline

A pipeline is three blocks in a YAML file. For example, Darija to English:

```yaml
source_language: ary
target_language: en
asr:
  name: mlx_stt
  params:
    model: fihriaLab/fihrIA-ASR-0.6B
    pass_language: false
translator:
  name: prompted_lm
  params:
    model: MBZUAI-Paris/Atlas-Chat-2B
tts:
  name: phonon
  params:
    language: en
```

And English to Darija, cloning the Moroccan voice of `sample.wav`:

```yaml
source_language: en
target_language: ary
asr:
  name: mlx_stt
  params:
    model: mlx-community/parakeet-tdt-0.6b-v3
    pass_language: false
translator:
  name: marian            # Terjman-Large v2.0
  params: {}
tts:
  name: omnivoice
  params:
    device: mps
    reference_audio: sample.wav
    reference_text: التلفون ديالي طاح وتهرس لي l'écran
```

Any value can be overridden on the command line with dotted keys. Run the
commands from the repository root, since `reference_audio` is a relative path.

### Adding a backend

1. Write `src/s2st/backends/<name>.py` with a class that implements one of the
   interfaces in `ports.py`, decorated with `@register("asr" | "translator" | "tts", "<name>")`.
2. Add an install extra in `pyproject.toml`.
3. Add its cases to `tests/test_contracts.py` (what any backend must do) and a
   stand-in test that runs without the model.

Our Moroccan TTS model will be added the same way.

## Benchmarks

`benchmarks/` measures every backend on FLEURS, FLORES+ and MoulSot extracts,
each job in a fresh process: ASR WER/CER, MT chrF and COMET, TTS round trip
(the generated speech transcribed back), end-to-end latency, real-time factor
and peak memory. `bench.py select` then picks the best chain for each of the
72 directions within a memory budget. The configs it chose are in
`configs/recommended/`; their header comments give the scores.

For the Darija pairs, for example:

| Direction | ASR | MT | TTS | RTF |
| --- | --- | --- | --- | --- |
| Darija → English | fihrIA-ASR 0.6B (CER 10.8) | Atlas-Chat 2B (chrF 50.8) | Phonon 31M | 0.21 |
| Darija → French | fihrIA-ASR 0.6B | NLLB 600M (chrF 47.7) | KittenTTS 2 mini | 0.43 |
| English → Darija | Parakeet v3 (WER 9.7) | Terjman-Large (chrF 40.7) | OmniVoice `ary` (round-trip CER 8.4) | 0.33 |
| French → Darija | Parakeet v3 | Hy-MT3 → Terjman pivot (chrF 39.2) | OmniVoice `ary` | 0.36 |

Streaming latency against quality for each policy and profile is in
[docs/streaming-benchmark.md](docs/streaming-benchmark.md).

```bash
python -m benchmarks.streaming_bench fake                     # no models
python -m benchmarks.streaming_bench real --config configs/recommended/en-fr.yaml --language en --n 5
```

## Known limitations

- No echo cancellation: use headphones.
- Delay builds up when the translation takes much longer to say than the
  original. Catch-up speed-up only partly compensates.
- The source language is chosen by the user, not detected.
- Network transport (WebSocket) and serving many sessions at once are not
  built yet. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Roadmap

- [x] M0 Walking skeleton: ports, registry, fake backends, offline cascade
- [x] M1 Offline baseline: real models, benchmark, a chosen pipeline per direction
- [x] M2 Local streaming pipeline, desktop app, simulator, speculative turns
- [ ] M2 Network transport (WebSocket)
- [ ] Our own Moroccan Darija TTS model
- [ ] M3 Better simultaneous policies and stabilization
- [ ] M4 Many sessions: batching, admission control, capacity
- [ ] M5 Direct S2ST backend, voice preservation
- [ ] M6 Robustness and optimization
- [ ] M7 Deployment and demo

## Acknowledgements

This project builds on the open models and libraries listed above, and on
the people who made Darija resources available: AtlasIA (MoulSot, Terjman),
fihrIA Lab, MBZUAI-Paris (Atlas-Chat), the Habibi-TTS and OmniVoice authors.
