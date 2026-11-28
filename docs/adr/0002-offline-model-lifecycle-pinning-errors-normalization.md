# 0002. Load models eagerly, pin by snapshot, fail loudly on contract breaks, normalize nowhere yet

- Status: proposed
- Date: 2026-11-28
- Milestone: M1

This ADR mostly records what the M1 code already does, so the choices are
written down before M2 builds on them. The two questions marked **open** are
still yours to decide.

## Context

M1 put 20+ real backends behind the three ports and benchmarked 72 directions
(results/bench/). Four questions from the roadmap came up along the way. The
break-it runs (`benchmarks/abuse.py`, results in `results/bench/abuse.jsonl`)
supply the evidence:

| Case | en→fr (Parakeet, Hy-MT3, KittenTTS) | ja→en (Whisper turbo, Hy-MT3, Kokoro) |
| --- | --- | --- |
| 30 s silence | empty transcript, no output | "ご視聴ありがとうございました" → spoken "Thank you for watching." |
| 30 s white noise | empty | "次回予告" → "Next Trailer" |
| 30 s synthetic music | empty | "Thank you for watching." again |
| 10-minute file | ASR 7,643 chars → MT **1,903 chars**, 102 s of output for 600 s of input | MT hit the token cap too |
| Undeclared language | Japanese speech → romanized gibberish labelled `en`, copied through MT and spoken | French speech → "日本の国の国の国…" repeated 100×, spoken for 45 s |

None of the ten cases raised an error. Every failure was silent: the pipeline
returned `ok` and played audio. The only signal was one log line from
`_mt.warn_if_truncated`, which nobody reads.

## 1. Model lifecycle

**Options.** (a) Load in the constructor. (b) Load lazily on the first call.
(c) Load in the constructor, plus an explicit `warm_up()` on the port.

**Decision.** (a) for now. Every adapter loads its weights in `__init__`, so a
built pipeline is ready to run, and loading time stays outside `run()`
spans. The first call still pays one-off costs (Metal kernel compilation,
allocator growth). The benchmark harness absorbs them with one warm-up call
it excludes from results. `s2st run` doesn't, so its first-call timings are
inflated.

**Open.** Add `warm_up()` to the ports in M2. A streaming session can't
afford a cold first utterance, and the requirements target 300 ms session
setup with models loaded. That's only possible if models stay loaded across
sessions, so model lifetime has to become longer than session lifetime.

## 2. Pinning for reproducibility

**As built.** Packages are pinned, weights are not.
- Packages: `results/bench/freeze-*.txt` records every installed version per
  environment. `benchmarks/envs.sh` pins the git-only dependencies (Irodori-TTS,
  dacvae) to commits.
- Weights: nothing records which snapshot a run used. The Hugging Face cache in
  `.model-cache/` holds a snapshot hash per model, but only on this disk.
  Transformers, NeMo and Phonon adapters accept `revision:`, but no config sets
  it, and the MLX adapters don't take one. ChatTTS can't be pinned (its package
  checks file hashes).

**Open.** Record the snapshot hash per run in the results, and set `revision:`
in `configs/recommended/*.yaml`, adding it to the MLX adapters? It costs one
line per backend and makes "the numbers in six months" real. Without it, a
model update upstream silently changes the chain the benchmark chose.

## 3. Errors

**Decision.** Already consistent in the code:
- Contract breaks raise `ValueError`: wrong sample rate, a language or pair the
  backend can't do (`_mt.unsupported_pair`).
- Library and runtime failures surface as `RuntimeError` or as the library's
  own exception, unwrapped.
- Empty input is never an error: silence gives an empty transcript, empty text
  gives empty text or zero-length audio.

**Gap the break-it runs found.** `CascadePipeline.run` doesn't say which stage
failed: an exception escapes with no stage name. The more serious failures
raise nothing at all:
- **Hallucination on non-speech.** Whisper invents YouTube outros. Parakeet
  and the other models with a CTC/TDT decoder don't.
- **Truncation.** The MT token cap (512) cuts long input. M2's segmenter makes
  this mostly moot, because utterances will be short.
- **Language mismatch.** `mlx_stt` returns the configured language even when
  the model detected another, and Parakeet always labels its output with the
  configured language.

**Proposed for M2.** A VAD gate before ASR, which removes the silence, noise
and music cases. Stage-tagged errors from the pipeline. A `Transcript.language`
that reports what the model detected rather than echoing the config. The
primary use case (detect the language of the person in front of the user)
depends on that last one.

## 4. Text normalization between stages

**Decision.** Nobody's job yet. Each ASR passes through whatever casing and
punctuation its model emits: Parakeet punctuates, Whisper Japanese doesn't.
Each translator takes that text as it comes. Scoring normalizes on its own side
(`benchmarks/score.py`), so the metrics aren't affected.

**Open.** For M2: does punctuation restoration belong to ASR (as part of
"final transcript") or to the policy layer (which needs sentence boundaries to
decide when to translate)? Leaning toward the policy layer, because that's
where the sentence boundary is used.

## Prediction

- With a VAD gate in M2, the silence, noise and music cases produce zero output
  audio for every ASR in the catalog, Whisper included.
- With `revision:` pinned in the recommended configs, re-running
  `benchmarks/run.sh` on a clean cache reproduces WER and chrF to within 0.5
  points.

## Consequences

- M2's ports must add `warm_up()` and keep models alive across sessions.
- The pipeline must report the failing stage before M2 adds concurrency. With
  three threads, an untagged exception is far harder to place.
- Language detection becomes a first-class output of ASR, not a config echo.

## Outcome (fill in later)
