# Translator backends

Five models plus a pivot, five adapter modules. A module is a calling
convention, not a model: models called the same way share a module and the
model is a config value. Shared helpers: `backends/_mt.py` (blank text, the
unsupported-pair error, token budget, greedy decoding, LLM output cleaning).

| Module | Calling convention | Models |
| --- | --- | --- |
| `nllb` | seq2seq, source language token + forced target token (FLORES-200 codes) | NLLB-200 600M / 1.3B / 3.3B |
| `marian` | seq2seq, one fixed pair per checkpoint, no language tokens | Terjman-Large-v2.0 (any opus-mt checkpoint) |
| `prompted_lm` | causal LM, chat template, a plain-text instruction (`prompt_format`) | Hy-MT3, Atlas-Chat |
| `translategemma` | image-text-to-text LM, structured user content with language codes | TranslateGemma 4B / 12B / 27B |
| `pivot` | two translators from the registry, through a pivot language | any two of the above |

**Verification status.** Every adapter passes `tests/test_translator_adapters_stubbed.py`,
which replaces the model library with a stand-in. "Verified" below means the
slow contract tests (`tests/test_contracts.py -m slow -k TestTranslatorContract`)
passed on this machine (macOS 26, Apple M5 Pro, 24 GB, Python 3.12, torch 2.15,
transformers 5.24.1, device `mps`) on real weights, each extra in its own
virtual environment.

Run them with `PYTHON=python3.12 src/test_asr_backends.sh nllb marian prompted-lm translategemma`.
Weights go to `.model-cache/`. The FLORES+ smoke test is `src/mt_smoke_test.py`
(needs the `mt-eval` extra); its rows are in `results/mt-samples/` (git-ignored).

## Model to config

Put the block under `translator:` in a pipeline config. Language codes are the
pipeline's: ISO 639-1 where one exists, ISO 639-3 otherwise (`ary` for Darija,
always Arabic script).

| Model | `name` | `params` | Directions | Extra | Test id | Size (weights) | Licence | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NLLB-200 distilled 600M | `nllb` | (defaults) | any pair of 202 FLORES-200 languages | `nllb` | `nllb` | 2.48 GB (fp32 .bin) | CC-BY-NC-4.0 | verified |
| NLLB-200 distilled 1.3B / 1.3B / 3.3B | `nllb` | `model: facebook/nllb-200-3.3B`, `dtype: float16` | as above | `nllb` | none | 5.48 / 5.48 / 17.58 GB | CC-BY-NC-4.0 | not run (same code path as 600M) |
| Terjman-Large-v2.0 (AtlasIA) | `marian` | (defaults: `source_language: en`, `target_language: ary`) | en -> ary only | `marian` | `terjman` | 0.48 GB (bf16; run in fp32) | CC-BY-NC-4.0 | verified |
| Hy-MT3-1.8B (Tencent) | `prompted_lm` | (defaults) | any pair of 99 languages; no Darija (`ar` is MSA) | `prompted-lm` | `hy-mt3` | 3.59 GB (bf16) | Apache-2.0 (LICENSE.txt adds nothing; no EU restriction) | verified |
| TranslateGemma 4B | `translategemma` | (defaults); `language_overrides: {ary: ar-MA}` to force Darija in (see below) | any pair of the ~500 codes in its chat template; no Darija | `translategemma` | `translategemma` | 8.64 GB (bf16) | Gemma Terms of Use; gated | verified |
| Atlas-Chat-2B (MBZUAI-Paris) | `prompted_lm` | `model: MBZUAI-Paris/Atlas-Chat-2B` | ary <-> en, fr, ar (six directions) | `prompted-lm` | `atlas-chat` | 5.25 GB (bf16) | Gemma Terms of Use | verified |
| Atlas-Chat-9B | `prompted_lm` | `model: MBZUAI-Paris/Atlas-Chat-9B` | as 2B | `prompted-lm` | none | 18.51 GB (bf16) | Gemma Terms of Use | **not verified on real weights**: not downloaded (over the 5 GB download limit, not approved), and its bf16 weights alone would take 18.5 of this machine's 24 GB unified memory |
| Pivot | `pivot` | `first: {name, params}`, `second: {name, params}`, `pivot_language: en` | whatever the two hops cover | none (the hops' extras) | `pivot-nllb` | the two hops | the two hops' | verified (over NLLB) |

Constructor parameters common to the model backends: `model`, `revision`,
`device` (default `mps`; `auto` picks cuda, mps, cpu), `dtype` (`float32` for the
seq2seq models, `bfloat16` for the LLMs), `max_new_tokens` (the cap, default 512),
`new_tokens_per_input_token` (default 3.0) and `new_tokens_margin`
(the per-call budget is ratio x source tokens + margin, capped), `max_input_tokens`
(longer input is refused with ValueError). `prompted_lm` adds `prompt_format`
(`hy-mt` or `atlas-chat`, inferred from the model id) and `repetition_penalty`
(None keeps the checkpoint's). `nllb` adds `join_cjk`.

Ready-made configs:
- `configs/darija_to_english.yaml`: fihrIA-ASR (mlx) -> NLLB ary -> en -> Kokoro.
- `configs/darija_to_japanese_pivot.yaml`: fihrIA-ASR (mlx) -> pivot (NLLB
  ary -> en, Hy-MT3 en -> ja) -> fake TTS.

```bash
python3.12 -m venv .venvs/nllb && .venvs/nllb/bin/pip install -e ".[dev,nllb,mt-eval]"
export HF_HUB_CACHE="$PWD/.model-cache/huggingface"
.venvs/nllb/bin/pytest -m slow -k "TestTranslatorContract and nllb"
.venvs/nllb/bin/python src/mt_smoke_test.py nllb
```

RESULTS_PLACEHOLDER

## Quality smoke test (reported, not asserted)

First 20 sentences of FLORES+ devtest, corpus chrF (sacrebleu chrF2), mean
latency per sentence on `mps` after one untimed warm-up call, shipped defaults
(greedy). 20 sentences is a smoke test: differences of a few points mean little.

| Backend | en->fr | fr->en | en->ja | en->ary | ary->en | ary->fr | fr->ary | ary->ja | ja->ary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NLLB 600M | 71.3 / 0.42 s | 66.8 / 0.34 s | 30.7 / 0.33 s | 35.9 / 0.47 s | 47.8 / 0.34 s | 47.2 / 0.42 s | 29.7 / 0.72 s | 21.6 / 0.33 s | 17.2 / 0.85 s |
| Terjman-Large-v2.0 | - | - | - | **40.5** / 0.14 s | - | - | - | - | - |
| Hy-MT3-1.8B | 70.4 / 0.93 s | **69.6** / 0.61 s | **47.1** / 0.90 s | - | - | - | - | - | - |
| TranslateGemma 4B | **71.7** / 1.62 s | 69.5 / 1.28 s | 43.7 / 1.54 s | - | - | - | - | - | - |
| Atlas-Chat-2B | - | - | - | 36.7 / 1.19 s | **48.2** / 0.80 s | 43.8 / 1.07 s | **35.0** / 1.26 s | - | - |
| pivot NLLB -> NLLB (via en) | | | | | | | | 24.9 / 0.71 s | 32.4 / 0.83 s |
| pivot NLLB -> Hy-MT3 | | | | | | | | **27.6** / 1.24 s | |
| pivot Hy-MT3 -> Terjman | | | | | | | | | **36.8** / 0.74 s |

For information only: TranslateGemma with `language_overrides: {ary: ar-MA}`
scored en->ary 36.4, ary->en 45.7, ary->fr 44.5, fr->ary 35.9, but its "Darija"
output is MSA (see below), so chrF overstates it. Load times were 3-5 s for
every backend (weights already cached). Rows: `results/mt-samples/<label>.tsv`.

Pivoting through English beats NLLB direct for Darija <-> Japanese in both
directions. Direct ja -> ary is the worst cell: fully vowelled Darija, and 9 of
21 calls stopped at the token budget (logged), some in repetition loops.

## End-to-end runs

Both configs ran on `sample.wav` (3.1 s) in one environment with
`.[mlx-stt,nllb,prompted-lm,kokoro]`:
- `darija_to_english.yaml`: ASR 0.58 s, translate 0.23 s, TTS 2.32 s; RTF 1.0.
  "My phone fell and asked why the screen" (quality is the model's).
- `darija_to_japanese_pivot.yaml`: ASR 0.19 s, translate 0.74 s; RTF 0.3.

**Upstream of the translator:** the fihrIA transcript through `mlx_stt` starts
with a leaked `language Darija` prefix (`language Darijaتلفون ديالي ...`), and the
translators faithfully translate it ("language Darija", `ダリジャ語`). That is an
ASR adapter issue, not fixed here.

## Licences to watch

Non-commercial weights: NLLB-200 and Terjman (CC-BY-NC-4.0). TranslateGemma
and Atlas-Chat fall under the Gemma Terms of Use (use restrictions in the
Gemma Prohibited Use Policy; TranslateGemma is gated on Hugging Face and you
accept the terms there). Hy-MT3 is Apache-2.0: its LICENSE.txt states that it
"does not impose any additional restrictions", so unlike earlier Tencent
Hunyuan releases it has no territory exclusion (no EU clause).

## Things the adapters had to absorb

**Terjman is not an NLLB checkpoint.** It is a MarianMTModel (separate source
and target SentencePiece models, no language tokens), hence its own module.
Its tokenizer_config says `target_lang: ar`, but it produces Darija; the pair
comes from the model card. Without `sacremoses` the Marian tokenizer only
warns and skips Moses punctuation normalisation of the input, so the extra
installs it.

**Checkpoints default to beam search or sampling.** NLLB and Terjman ship
`num_beams: 4`; Hy-MT3, TranslateGemma and Atlas-Chat ship `do_sample: true`
with their own temperature / top-k / top-p. Every adapter passes `do_sample=False,
num_beams=1` and unsets the sampling knobs (`_mt.GREEDY`). NLLB also ships
`max_length: 200`, which Transformers reports as conflicting with
`max_new_tokens`; it is unset too. Hy-MT3's `repetition_penalty: 1.05` is kept
(deterministic).

**The output budget depends on the language pair.** With max_new_tokens = 2 x
source tokens, NLLB cut real translations short on fr -> ary (6 of 20 FLORES+
sentences), en -> ary (1) and ja -> ary (9): Japanese is token-dense, and NLLB
writes Darija with full vowel marks. The default ratio is now 3.0, which
covers every non-runaway output measured except vowelled ja -> ary. Hitting
the budget is logged (`s2st.translator`, "may be truncated"), because the
Translation type cannot say so.

**NLLB output needs care in two directions.** Japanese and Chinese come out
word-segmented (`他 の 専門家 たち`), as in its training data; `join_cjk`
removes spaces between CJK characters. ja -> ary comes out fully vowelled and,
under greedy decoding, ran away to the 512-token cap on 2 of 20 sentences
(`دْيَالْ الجُمْهُورْ` repeated). Not fixed in the adapter: see the pivot numbers.

**Language names, not codes, for the LLMs.** Hy-MT3 wants the full English
name of the target only ("into Japanese"), and its README lists 102 languages
that are 99 base codes (zh-TR, kk-Cyrl, mn-Cyrl are script variants).
When Chinese is involved the card's Chinese prompt is used, since the card
says names follow the prompt's language. Atlas-Chat's card gives no
translation prompt at all; the adapter uses the one from the authors'
evaluation set (DarijaBench): `ترجم من الإنجليزية للدارجة:\n<text>`, which
needs the Arabic preposition-article contraction (ل + الدارجة = للدارجة).

**TranslateGemma's chat template is the language list.** It embeds a table of
~500 codes and raises a Jinja error on any other. The adapter parses that table
from the loaded template and refuses unknown codes with the port's ValueError
first. It has no Darija. `ar-MA` exists but is labelled "Arabic": forcing
`ary -> ar-MA` (`language_overrides`) produced MSA, not Darija, and once a
Cyrillic-Arabic mix (`إхуд` for "Ehud"), so the default refuses `ary`.
It loads as an image-text-to-text model, and AutoProcessor refuses to load,
even for text only, unless an image backend is installed (with Pillow hidden:
"Could not load any image processor class ... Missing optional dependencies:
torchvision, Pillow"). The extra installs both; Pillow alone may be enough
(transformers lists a Pillow-only `Gemma3ImageProcessorPil`), not tested.

**Hy-MT3's card says `trust_remote_code=True`**, but the repo ships no code:
`hunyuan_v1_dense` is native in transformers >= 5.6. The adapter does not pass it.
Transformers 5.24 warns that it ignores keys of the checkpoint's dynamic RoPE
config (`alpha`, `beta_fast`, ...); harmless at these input lengths as far as
the scores show, not investigated further.

**The cleaning rules never fired.** On 220 real FLORES+ outputs (Hy-MT3,
TranslateGemma, Atlas-Chat) the raw answer already was the translation alone:
no labels, quotes, notes or think tags. The seven rules in `_mt.clean_llm_output`
are defensive, each with a stand-in test.

**FLORES+ is gated** (auto-approval on Hugging Face). Atlas-Chat's own
DarijaBench evaluates on the same FLORES+ devtest sentences, so its numbers
here are on the authors' test set; whether any of them are in its training
mixture (Darija-SFT-Mixture) was not checked.

**The contract fixture skipped on a name registry.py does not define**
(`registry.MissingDependencyError`); the translator fixture now catches the
same fallback the TTS fixture uses, so a missing library skips instead of erroring.
