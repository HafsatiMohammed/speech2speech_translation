# simul-s2st

Real-time speech-to-speech translation, built as a system-design study: the
models are off-the-shelf, the engineering around them is the subject.

**Status:** M0, walking skeleton. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
make install
make test        # contract + pipeline tests, no models needed
make selftest    # runs the cascade on synthetic audio with fake backends
s2st run your.wav out.wav --config configs/fake.yaml
```

With the fake backends the output is a row of tone bursts, one per "word".
That is intended: the plumbing is real, the models are not there yet.

## Architecture (today)

```mermaid
flowchart LR
    wav[audio file] --> R[resample] --> A[ASR port] --> T[Translator port] --> S[TTS port] --> out[audio file]
    cfg[(YAML config)] -.-> reg[registry] -.-> A & T & S
    A & T & S -.-> tr[Trace: one span per stage]
```

| Path | Role |
| --- | --- |
| `src/s2st/ports.py` | The three interfaces the pipeline depends on |
| `src/s2st/registry.py` | Backend name -> factory, lazily imported |
| `src/s2st/backends/fake.py` | Deterministic models with tunable speed |
| `src/s2st/pipeline.py` | Offline cascade |
| `src/s2st/timing.py` | Spans; every latency number goes through here |
| `tests/test_contracts.py` | What a backend must do to be pluggable |
| `docs/adr/` | One short record per design decision |

## Results

Nothing measured yet. This section gets filled from M1 onward, by commands
anyone can rerun, never by hand.

## Milestones

- [x] M0 Walking skeleton
- [ ] M1 Offline baseline with real models and topline numbers
- [ ] M2 Streaming transport and pipeline, one session
- [ ] M3 Simultaneous policies and stabilization
- [ ] M4 Many sessions: batching, admission control, capacity
- [ ] M5 Direct S2ST backend, voice preservation, multilingual
- [ ] M6 Benchmark, robustness, optimization
- [ ] M7 Deployment, UI, report, demo
