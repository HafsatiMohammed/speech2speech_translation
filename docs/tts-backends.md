# TTS backends

Thirteen targets, thirteen adapter modules (one per library; `drama3` reuses
`openai_speech`). Models that share a library share an adapter; the model is
then a config value, not code. Shared helpers: `backends/_tts.py` (language
mapping, mono float32 conversion, clipping, seeding) and `backends/_http.py`
(blocking stdlib HTTP for the three clients).

**Verification status.** Every adapter passes `tests/test_tts_adapters_stubbed.py`,
which replaces the model library (or the remote server) with a stand-in. The
HTTP clients are tested against a local fake server, never a paid endpoint.
"Verified" below means the slow contract tests (`tests/test_contracts.py -m slow`)
passed on this machine (macOS 26, Apple Silicon, Python 3.12) on real weights,
each extra in its own virtual environment.

Run them with `src/test_asr_backends.sh <extra> ...` (ASR and TTS extras alike).
Weights are downloaded into `.model-cache/` inside the repo. Samples of each
verified backend are in `results/tts-samples/` (git-ignored).

## Model to config

Put the block under `tts:` in a pipeline config. Rate is the native output
rate; no adapter resamples.

| Model | Platform | `name` | `params` | Extra | Test id | Rate | Licence (weights) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kokoro-82M | CPU / CUDA / MPS | `kokoro` | (defaults); `voice`, `speed`, `english_variant: a\|b` | `kokoro` | `kokoro` | 24000 | Apache-2.0 | verified |
| KittenTTS mini 0.8 | CPU | `kittentts` | (defaults); `voice: Bruno`, `speed` | `kittentts` | `kittentts` | 24000 | Apache-2.0 | verified |
| KittenTTS 2 mini (multilingual) | CPU | `kittentts` | `model: KittenML/kitten-tts-2-mini` | `kittentts` | `kittentts-2-mini` | 24000 | Apache-2.0 | verified (FR) |
| Pocket TTS (Kyutai) | CPU | `pocket_tts` | `language: en` (or fr, de, es, it, pt, nl), `voice: alba` | `pocket-tts` | `pocket-tts`, `pocket-tts-fr` | 24000 | CC-BY-4.0 (voice-cloning repo gated) | verified |
| MMS-TTS (Meta) | CPU / CUDA / MPS | `mms_tts` | `language: en` (any ISO 639-1/3 with a `facebook/mms-tts-<iso3>` repo) | `mms-tts` | `mms-tts`, `mms-tts-ara` | 16000 | CC-BY-NC-4.0 | verified (eng, ara) |
| Qwen3-TTS 1.7B CustomVoice | Apple Silicon | `mlx_tts` | (defaults); `voice: aiden`, `instruct` | `mlx-tts` | `mlx-qwen3-tts` | 24000 | Apache-2.0 | verified |
| Phonon 31M EN (Gradium) | CPU | `phonon` | (defaults); `model: gradium/phonon-31m-en`, `language: en` | `phonon` | `phonon` | 24000 | Apache-2.0 | verified (EN; 40m FR repo gated, not run) |
| ChatTTS | CPU / CUDA / MPS | `chattts` | (defaults); `seed` picks the speaker, `refine_text: false` | `chattts` | `chattts` | 24000 | CC-BY-NC-4.0 | verified |
| OmniVoice (k2-fsa) | CUDA / MPS / CPU | `omnivoice` | `device: mps` | `omnivoice` | `omnivoice` | 24000 | CC-BY-NC (weights, per model card); code Apache-2.0 | verified (EN) |
| OmniVoice, Moroccan Arabic | MPS | `omnivoice` | `device: mps`, `reference_audio: sample.wav`, `reference_text: <its transcript>`; language `ary` | `omnivoice` | `omnivoice-ary` | 24000 | as above | verified |
| Irodori-TTS v4.1 Small (Japanese) | CPU / CUDA / MPS | `irodori_tts` | (defaults); `caption`, `reference_audio` | `irodori-tts` (+ `--no-deps` packages, below) | `irodori-tts` | 48000 | MIT | verified |
| Habibi-TTS, Specialized MAR (Darija) | CUDA / MPS / CPU | `habibi` | `reference_audio`, `reference_text` (required); `checkpoint: Specialized`, `dialect: MAR` | `habibi` | `habibi` | 24000 | Apache-2.0 per model card body; repo metadata says CC-BY-NC-SA-4.0 (see below) | verified |
| Habibi-TTS, Unified (Darija) | CUDA / MPS / CPU | `habibi` | as above with `checkpoint: Unified`, `dialect: MAR` | `habibi` | `habibi-unified` | 24000 | **CC-BY-NC-SA-4.0** (non-commercial, share-alike) | verified |
| Any OpenAI-compatible `/v1/audio/speech` | any (HTTP) | `openai_speech` | `base_url`, `model`, `voice`, `api_key_env`, `response_format: pcm\|wav`, `sample_rate`, `languages`, `language_field`, `extra_body`, `timeout` | `openai-speech` (empty) | `openai-speech` | `sample_rate` param | depends on the server | verified against a local mlx-audio server (Qwen3-TTS); not run against OpenAI |
| Fish Audio Drama-3 via SGLang Omni | CUDA server | `drama3` | `base_url`, `reference_audio`, `reference_text`, `temperature`, `top_p`, `top_k`, `seed`, `api_key_env: DRAMA3_API_KEY` | `drama3` (empty) | none | 44100 | "other" on the Hub; see the model card | **not verified on real weights**: needs a CUDA SGLang Omni server; weights are 41.5 GB |
| MiniMax speech T2A v2 | any (HTTP) | `minimax` | `base_url`, `model: speech-2.8-hd`, `voice`, `api_key_env: MINIMAX_API_KEY`, `speed`, `vol`, `pitch`, `sample_rate`, `language_boost` | `minimax` (empty) | none | `sample_rate` param (default 32000) | commercial API | **not verified**: paid API, no key provided |

Ready-made configs:
- `configs/offline_whisper_kokoro.yaml`: faster-whisper + Kokoro, a real ASR
  and a real TTS (the translator is still the fake). Ran end to end with
  `s2st run`.
- `configs/darija_habibi_unified.yaml`: Habibi Unified, dialect MAR.
- `configs/darija_omnivoice.yaml`: OmniVoice with language `ary` on MPS.

Both Darija configs clone the voice of `sample.wav`. Its transcript,
`التلفون ديالي طاح وتهرس لي l'écran`, is in `data/darija_ref.txt`, and the
configs repeat it, because a config value cannot point to a file. Both ran
through `s2st selftest`.

```bash
uv venv --python 3.12 .venvs/habibi && uv pip install --python .venvs/habibi/bin/python -e ".[dev,habibi]"
export HF_HUB_CACHE="$PWD/.model-cache/huggingface"
.venvs/habibi/bin/pytest -m slow -k habibi
```

## Round trip

Each verified sample was transcribed back: with `faster_whisper` (`small`) for
the other languages, and for Darija with `mlx_stt` and `fihriaLab/fihrIA-ASR-0.6B`.
The numbers are reported, not asserted. Every English, French and Japanese
sample came back at CER 0.0. Pocket TTS and MMS were measured in English
only. The three Darija samples (OmniVoice `ary`, Habibi Specialized,
Habibi Unified) scored 0.071. They differ from the reference only in spelling
(`نخرجوا` / `نخرجو`, `في` / `فـ`). For scale, the real recording `sample.wav`
scores 0.091 through the same ASR.

## Install notes

- **Irodori-TTS is not on PyPI** and its own requirements over-pin. The
  `irodori-tts` extra lists its runtime dependencies. The script then installs
  `irodori-tts`, `dacvae` (both from git, at pinned commits) and
  `descript-audiotools==0.7.2` with `pip install --no-deps`. Read `no_deps_for`
  in the script.
- **Habibi pins torch and torchaudio to 2.8.** If the resolver picks torchaudio
  2.11 next to torch 2.8, torchaudio fails to load with a "Symbol not found"
  dlopen error.
- **ChatTTS imports `requests`** without declaring it, so the extra adds it.
- **The HTTP extras are empty**, because the clients use only the standard
  library plus numpy and soundfile, which the core install already has. They
  exist so the script can treat the HTTP clients like every other backend.
- **openai-speech is tested against mlx-audio's server**
  (`mlx-audio[server]==0.6.8`, port 8765). The script starts the server in
  its own environment (`.venvs/mlx-audio-server`) and stops it afterwards.
  `S2ST_OPENAI_SPEECH_URL` points the case at another server.
- **Gated repos.** `kyutai/pocket-tts`, which holds the voice-cloning weights,
  is gated. It downloaded here only because this machine has a Hugging Face
  token with access. Without one, the library silently uses
  `kyutai/pocket-tts-without-voice-cloning`, where preset voices work and
  cloning from audio does not. `gradium/phonon-40m-*` is also gated (HTTP 403
  here), so the French Phonon case was dropped.

## Licences to watch

Non-commercial weights: MMS-TTS, ChatTTS and OmniVoice (CC-BY-NC), and Habibi
Unified (CC-BY-NC-SA-4.0, which also requires derived models to be shared
under the same licence). **The Habibi model card is inconsistent.** Its body
licenses the Unified, SAU and UAE checkpoints CC-BY-NC-SA-4.0 and ALG, EGY,
IRQ, MAR and MSA Apache-2.0, but the repo metadata says cc-by-nc-sa-4.0 for
all of it. Treat Specialized MAR as non-commercial until the authors clarify.

## Things the adapters had to absorb

**Language: every library has its own scheme, and none rejects what it cannot
speak.** The adapters map ISO 639-1 and 639-3 codes to each library's codes
(Kokoro's one-letter codes, OmniVoice's ids, MMS repo names, Pocket config
names, MiniMax's `language_boost` names, Habibi dialects), strip region
suffixes, and raise `ValueError` for anything else. OmniVoice falls back to
another language without saying so. Kokoro's own pipeline happily speaks
English phonemes for French text. The speech-to-speech reference maps German to
English.

**Some libraries fix the language when the model loads.** Pocket TTS loads a
config per language, MMS loads a model per language, Phonon fixes its text
normalizer at load time, and a Habibi checkpoint is per dialect. An instance of
these speaks one language, given in the constructor; `synthesize` checks the
`language` it receives against that.

**Hidden length limits.** Kokoro truncates phonemes past 510 with only a
warning. Kitten 0.8 has a 512-token limit, so the adapter splits chunks until
they fit. Irodori caps at 256 tokens and 30 s. MMS would truncate, so the
adapter disables truncation. Habibi chunks by bytes per second of reference,
and speaks any input under 10 bytes at speed 0.3.

**Hidden concurrency.** Habibi's non-streaming path synthesizes chunks in a
thread pool. The adapter takes the sequential `streaming=True` path and joins
the pieces, which loses Habibi's cross-fade at chunk boundaries. MLX (Qwen3-TTS)
is not thread-safe, as noted for ASR.

**Randomness lives in globals.** ChatTTS, OmniVoice, F5/Habibi, Pocket and MMS
draw from the global torch RNG. The adapters seed it, and numpy, `random` and
MLX where they are loaded, before every call when `seed` is set. Fixed-seed
determinism was checked for ChatTTS.

**ChatTTS has several traps.** Its default parameter objects are shared and
mutable, so the adapter builds new ones per call. It downloads into the working
directory unless it gets a custom path. Its text refinement rewrites the input,
so the adapter turns it off by default. It strips samples with |x| ≤ 1e-5.

**The sample rate is not always known before loading.** Irodori's rate comes
from its codec (48 kHz) and MMS's from the model config. HTTP backends cannot
know theirs at all, so `sample_rate` is a parameter, and a WAV that declares
another rate is an error, not a silent resample.

**Output is not always float32 mono.** The libraries return torch bf16/fp16,
MLX arrays, int16 PCM or 2-D arrays. `_tts.to_mono_float32` handles all of
these. It clips but never rescales, and it raises `RuntimeError` on NaN or Inf.

**Upstream bugs found.** Habibi's CLI and eval dialect lists repeat "IRQ" where
"MAR" belongs, so upstream tooling cannot select Specialized MAR. The adapter
resolves checkpoint files itself. `f5_tts` is a namespace package with no
`__file__`, so the adapter finds its config through `__path__`.

**HTTP.** Every failure (an HTTP status, a refused connection, a timeout, a
MiniMax `base_resp.status_code` inside an HTTP 200 response) becomes a
`RuntimeError` naming the backend, with the code when there is one. Keys are
read from the environment variable named by `api_key_env`, sent only as a
header, removed from echoed error bodies, and never logged. By default Drama-3
reads `DRAMA3_API_KEY`, not `OPENAI_API_KEY`, so a local server never receives
an OpenAI key.
