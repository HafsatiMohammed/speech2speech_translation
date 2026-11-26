# 0001. Put each model behind a port, select by name, and ship fake backends

- Status: accepted
- Date: 2026-11-26
- Milestone: M0

## Context

The project will run many models per stage over its life, and most of the
interesting work (queues, policies, batching) must be testable without a GPU.
The pipeline therefore must not import any model library.

## Options

1. Call model libraries directly from the pipeline. Fastest to write; every
   model swap edits pipeline code, and CI needs weights.
2. Abstract base classes that backends inherit from.
3. Structural interfaces (`typing.Protocol`) plus a name-to-factory registry,
   with deterministic fake backends as first-class citizens.

## Decision

Option 3. Three Protocols in `ports.py` (ASR, Translator, TTS). Backends
register by name and are imported lazily, one module per backend. The pipeline
resamples to the rate each backend declares; backends never resample. Fake
backends are deterministic and have a speed parameter.

## Prediction

- Adding a real backend touches one new file, one config line and one test line.
- A slow stage can be simulated in CI by changing `rtf` in a YAML file.

## Consequences

- Wrapping a library is the adapter's problem; quirks stay out of the pipeline.
- The contract tests are the definition of "pluggable". Anything they do not
  check is not guaranteed.
- Lazy import means a typo in a backend name fails at build time, not at
  import time. `registry.build` has to give a good error.

## Known weaknesses, to be revisited in M2 and M5

- The ports are batch-shaped: complete input, complete output. No partial
  results, no revisions.
- Calls are synchronous and cannot be cancelled.
- There is no notion of per-session state, which streaming ASR needs.
- Three stages with text in the middle is assumed. A direct speech-to-speech
  model does not fit.
- `Trace` assumes one thread and one clock.

## Outcome

(fill in after M1)
