# Roadmap

No dates. Each milestone ends when its "done when" list is true, not when a week is over.

## How to get the learning out of it

The models are the part you already know. The plan is built so that most of your
hours go to the parts you do not: flow control, concurrency, protocols, capacity,
failure. Five habits make that happen.

1. **Decide on paper before code.** Each milestone opens with questions. Answer
   them in a one-page ADR (`docs/adr/`) *before* implementing, including the
   options you rejected. When the implementation proves the ADR wrong, do not
   edit it: add a new ADR that supersedes it. The trail of wrong-then-corrected
   decisions is the most valuable thing in the repo, for you and for a reader.
2. **Fakes first.** Every pipeline feature must work against
   `backends/fake.py` in CI before it meets a real model. If a bug only
   reproduces with a GPU attached you cannot study it.
3. **Measure before you build.** Each milestone starts by making the thing you
   are about to change observable. No latency number without a span behind it.
4. **Break it on purpose.** Each milestone ends with a short list of abuses.
   Predict what will happen, write the prediction down, then run it. The gap
   between prediction and result is where the learning is.
5. **Keep a journal.** `docs/journal.md`, dated, messy, a few lines per session:
   what surprised you. It is the raw material for the report and for interviews.

## Three changes to the original six-week plan

- **Evaluation moves from week 5 to day 1.** A replay harness and tracing come
  before the microphone. Optimizing in week 5 a system you could not measure in
  week 2 means four weeks of guessing.
- **A multi-session milestone is added (M4).** One user on one GPU is a demo.
  Batching, admission control, overload behaviour and capacity planning are
  where most of what people call system design lives, and the original plan
  never left the single-user case.
- **The microphone and the React UI shrink.** Both are I/O skins. The file
  replay client is the real client for 95% of the work because it is
  reproducible.

## Before M1: write the requirements

Fill `docs/design/requirements.md`. One choice in it shapes everything else:

- **One-way interpretation** (a talk, a lecture): the listener tolerates a few
  seconds of lag, speech is long-form, there is no turn-taking.
- **Two-way conversation**: lag above about a second breaks turn-taking, you
  need echo handling and barge-in, and sessions are symmetric.

Pick one as the primary use case and put the other under non-goals. Then set
target numbers, even as guesses to be revised after M1. For calibration, Meta
describes SeamlessStreaming as operating at around two seconds of latency.

---

## M0. Walking skeleton (done)

What is in the repo now: ports, registry, config, fake backends, offline
cascade, tracing, contract tests, CI.

**Your first exercise is to criticize it.** Read `ports.py` and write down, in
the journal, at least three things that cannot survive streaming. Then read
ADR 0001 and compare with its "known weaknesses" section.

---

## M1. Offline baseline and topline numbers

**Why.** You need a quality ceiling. Every streaming result later is reported
as "x points below offline, at y seconds of lag". Without the offline number
the streaming numbers mean nothing.

**Build**
- Three real adapters, one module each in `src/s2st/backends/`, registered,
  each added to `tests/test_contracts.py` as a slow case.
- `configs/offline.yaml`. Swapping a model must be a one-line change.
- An eval command over a small fixed set (50 to 100 utterances of one language
  pair is enough; FLEURS and CoVoST 2 both work) that writes one JSON file:
  WER for ASR, chrF/COMET for text translation, ASR-BLEU or ASR-chrF for the
  speech output, RTF per stage, peak GPU memory.

**Decide first (ADR)**
- Model lifecycle: load in the constructor or lazily? Who pays the first-call
  warm-up, and does it pollute your latency numbers?
- Where do model revisions get pinned so the numbers are reproducible in six months?
- Errors: which failures are the backend's to absorb (silence, empty text,
  out-of-vocabulary language) and which propagate? As what types?
- Text normalization between stages (casing, punctuation, numbers): whose job?

**Break it.** Feed 30 s of silence, 30 s of music, a 10-minute file, a
language the config did not declare. Which stage misbehaves first, and does
the pipeline tell you which one it was?

**Done when**
- `pytest -m slow` passes the contract tests for all three real backends.
- One command regenerates the results table in the README.
- You can name the slowest stage and its share of total time from the trace.

**Concepts.** Dependency inversion, contract tests, config as data,
reproducibility, baseline before optimization.

---

## M2. Streaming, one session

**Why.** This is where the system stops being a function call and becomes a
set of concurrent stages with different speeds. Almost every hard problem in
the project first appears here in small form.

**Build, in this order**
1. **Replay client.** Streams a file over the WebSocket at real-time pace and
   logs every event it receives with a timestamp. This is the measurement
   instrument. The microphone client comes last and reuses its code.
2. **Wire protocol**, written down in `docs/protocol.md` before the server
   exists: binary audio frames, JSON control messages, a handshake that
   negotiates languages and sample rate, sequence numbers, a version field.
3. **New streaming ports.** Redesign `ports.py` for incremental input and
   output. Keep the offline ports working through an adapter so M1's eval
   still runs.
4. **Server.** One pipeline per session, one task per stage, bounded queues
   between them: ingest -> VAD/segmenter -> ASR -> translation -> TTS -> egress.
5. **Client playback** with a jitter buffer.

**Decide first (ADR, one per bullet is fine)**
- Queue policy per stage when full: block, drop oldest, drop newest, or
  coalesce? The right answer differs per stage. Audio into ASR and audio out
  of TTS do not want the same policy.
- Inference is blocking and holds the GIL in places. Thread pool, process, or
  a separate server? What does the event loop do meanwhile?
- Two clocks: audio time (sample index) and wall time. Which one is every
  timestamp in the protocol, and where is latency defined as their difference?
- The client disconnects mid-utterance. Who cancels the in-flight inference,
  and how do you prove no task leaked?
- WebSocket runs over TCP, so a lost packet stalls everything behind it. Write
  the WebRTC comparison even if you stay on WebSocket.

**Break it** (all with fake backends, all in CI afterwards)
- Set `asr.rtf: 2.0` in the config so ASR is twice slower than real time. Run
  five minutes. Is memory flat? What did the listener experience?
- Kill the client mid-stream 100 times in a loop. Count tasks and open sockets.
- Stream 30 minutes. Plot lag over time. Does it drift?
- Send frames out of order and a frame of the wrong size.

**Done when**
- The replay client prints time-to-first-audio and lag percentiles (p50, p95).
- Queue depths are visible while it runs.
- There is no unbounded queue anywhere, and you can say what each one does when full.
- The whole streaming path has a CI test on fake backends that is not flaky.

**Concepts.** Backpressure, bounded buffers, flow control, structured
concurrency and cancellation, protocol design and versioning, time domains,
head-of-line blocking.

**Read after your own design, not before:** `huggingface/speech-to-speech`
(a cascaded voice pipeline built on threads and queues) and Nathaniel J.
Smith's "Notes on structured concurrency". Compare their answers with yours.

---

## M3. Simultaneous policies and stabilization

**Why.** Translating only at utterance end is consecutive interpretation.
Simultaneous means committing to output before the input is complete, and
speech output cannot be taken back. The whole milestone is about one question:
*where is the commit point?*

**Build**
- A policy interface, with at least: wait-for-endpoint (baseline),
  LocalAgreement-n on ASR hypotheses, wait-k on translation, and
  retranslation with a stable prefix.
- An event model with explicit commit semantics: text that may still change
  versus text that is final. Only final text reaches TTS.
- TTS chunking at clause boundaries so synthesis starts before the sentence ends.
- Concurrent inference: speculative requests, cancelling stale ones,
  latest-wins queues.
- Latency metrics computed by the replay harness: AL, LAAL, ATD, plus an
  erasure/flicker rate for the unstable text.

**Decide first (ADR)**
- The event log: append-only with retractions, or mutable state with
  snapshots? What does a late-joining client need?
- ASR revises a word that was already committed and spoken. What happens?
- When two hypotheses are in flight and the older one returns last, what
  guarantees it is discarded? (Sequence numbers, idempotency.)
- How much wasted GPU work is acceptable for a given latency gain? Measure it.

**Break it.** Feed speech with long pauses mid-sentence, then speech with no
pauses for 60 s. Feed a language pair with strong reordering (verb-final into
verb-medial) and watch wait-k suffer.

**Done when**
- One figure: quality against latency, three or more policies, several
  settings each, with the M1 offline number as a horizontal line. This is the
  headline figure of the report.
- The fake backends prove, in CI, that committed text is never retracted.

**Concepts.** Commit and revision semantics, speculative execution, work
shedding, ordering and idempotency, the latency/quality trade-off as a product
decision rather than a technical one.

**Read:** Macháček et al. 2023, "Turning Whisper into Real-Time Transcription
System" (LocalAgreement); the SimulEval toolkit for the metric definitions.

---

## M4. Many sessions

**Why.** This milestone is the one that was missing. It is where the
vocabulary of system design interviews (capacity, tail latency, overload,
statefulness) becomes something you have measured yourself.

**Build**
- Split the gateway (sessions, sockets, cheap, I/O-bound) from the inference
  workers (GPU-bound). In one process first, then across a process boundary.
- Dynamic batching across sessions for at least one stage.
- Admission control: a session limit and an explicit "busy" answer.
- A degradation ladder under load, for example larger chunks, then a smaller
  model, then text-only output.
- Health and readiness endpoints, timeouts on every cross-boundary call.
- A load generator: N replay clients with staggered starts.

**Decide first (ADR)**
- Streaming ASR keeps state per session. Where does it live? What happens to
  the sessions on a worker that dies? Can a session move?
- Batching trades latency for throughput. What is the maximum wait before a
  partial batch is sent, and how did you choose it?
- Fairness: one session sends continuous speech, nine are mostly silent. Who
  gets the GPU?
- Retries: when is retrying a streaming request correct, and when does it
  make an overload worse?

**Break it.** Ramp sessions until p95 latency doubles, then keep going. Kill
a worker under load. Start 50 sessions in the same second.

**Done when**
- A capacity curve for your hardware: p95 lag against concurrent sessions,
  with and without batching.
- Overload produces refusals or degraded service, never unbounded lag.
- The report contains a back-of-envelope estimate for 1,000 concurrent
  sessions (GPUs, cost, the first bottleneck) with the arithmetic shown.

**Concepts.** Capacity planning, queueing near saturation, tail latency,
batching, admission control and load shedding, stateful versus stateless
services, sticky routing, failure isolation.

**Read:** the "Handling Overload" and "Service Level Objectives" chapters of
the Google SRE book; Kleppmann, *Designing Data-Intensive Applications*, the
chapters "The Trouble with Distributed Systems" and "Stream Processing".

---

## M5. Direct backend, voice preservation, multilingual

**Why.** A second, structurally different backend is the test of every
abstraction built so far. The cascade has text in the middle; a direct model
takes audio in and gives audio out, with text as a side channel.

**Build**
- A direct speech-to-speech backend behind the same session interface.
  Candidates: SeamlessStreaming (`facebook/seamless-streaming`) or Kyutai's
  Hibiki family (`kyutai-labs/hibiki`, `kyutai-labs/hibiki-zero`).
- Voice preservation for the cascade: a zero-shot TTS conditioned on the first
  seconds of the speaker. That is new per-session state with a lifetime.
- Multilingual: language identification, routing by language pair, a model
  pool with a memory budget and an eviction policy.

**Licence check before you choose.** The SeamlessStreaming model card lists
CC BY-NC 4.0, so it is fine to study and benchmark and not something to build
a commercial claim on. The original Hibiki model card lists CC-BY and
French-to-English only. Check the Hibiki-Zero card yourself. Record the
licence of every model in the README.

**Decide first (ADR)**
- Did the direct backend fit without touching the gateway, the protocol or
  the client? Everything it forced you to change is a place where the
  abstraction had quietly assumed a cascade. List them.
- Cold start: a session asks for a language pair that is not loaded. Wait,
  refuse, or fall back?
- The voice reference is biometric data. How long is it kept, where, and how
  does the user know? Put the answer in the report.

**Done when**
- The M3 harness produces the same quality/latency figure for cascade and
  direct, side by side, same test set.
- Switching backend is a config change.

**Concepts.** Abstraction boundaries and leaks, plugin architecture, resource
pools, cold start, data retention.

---

## M6. Benchmark, robustness, optimization

By now the metrics exist; this milestone makes them systematic.

**Build**
- One command that produces the full benchmark report: per-stage latency
  waterfall, quality, GPU memory, capacity.
- Robustness sweeps: SNR, reverberation, overlapping speakers, code-switching,
  long sessions, and network impairment (delay, jitter, loss) with `tc netem`
  or a fault-injecting proxy.
- Optimizations chosen from the waterfall, largest bar first: quantization or
  a compiled runtime, time-to-first-chunk in TTS, batching parameters.
- A performance regression test in CI on fake backends, so pipeline overhead
  cannot creep up unnoticed.

**Rule.** Every optimization is a before/after pair from the same command,
committed with the change. An optimization without a measurement is reverted.

**Done when** the report can be regenerated from a clean checkout, and you can
state your SLOs and whether the system meets them at the capacity found in M4.

**Concepts.** SLOs and error budgets, profiling, regression benchmarks, fault
injection.

---

## M7. Deployment and portfolio

**Build**
- Docker images (decide: weights baked in or mounted, and why), a compose file
  with gateway, worker, Prometheus and Grafana.
- A small React client: live captions with unstable text visually distinct,
  a lag meter, language selection. Keep it small.
- Authentication and rate limiting on the socket. A stated audio retention policy.
- A licence for the repo.

**The report** is a design document, not a diary: requirements and SLOs,
architecture, the ADR trail including the reversals, results, limits, and a
closing section on what changes at 100 times the load.

**The demo video** (about three minutes) should show one failure handled, not
only the happy path: a slow stage or a killed worker, the dashboard, and the
system degrading the way you designed it to.

**Done when** a stranger can clone, `docker compose up`, and reproduce one
number from the report.
