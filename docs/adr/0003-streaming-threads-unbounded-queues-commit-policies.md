# 0003. Stream with one thread per stage, unbounded monitored queues, and pluggable commit policies

- Status: accepted
- Date: 2026-12-05
- Milestone: M2 (and the policy half of M3)

## Context

M2 turns the batch cascade into a live interpreter for one local user: a
desktop app, a microphone, headphones. The roadmap sketched M2 as a WebSocket
server with an asyncio task per stage and bounded queues. The requirements
(docs/design/requirements.md) put the first use case on one machine, and the
brief for this milestone asked explicitly for threads and unbounded FIFO
queues, a desktop GUI, and commitment policies (which the roadmap had left for M3).

All backends behind the ports are batch models: none decodes incrementally,
none translates prefix-to-prefix, and TTS synthesizes whole strings.

## Options

**Concurrency.** (a) asyncio with inference in a thread pool; (b) one
`threading.Thread` per stage; (c) one process per stage.
**Queues.** (a) bounded with a per-stage overflow policy (block, drop oldest,
coalesce); (b) unbounded, with depth and age monitoring, and coalescing done
by the consumer.
**Streaming ASR.** (a) native incremental decoding (not offered by any backend);
(b) rolling window and LocalAgreement (whisper_streaming); (c) AlignAtt
(SimulStreaming), which needs decoder cross-attention that the port does not expose.

## Decision

- Threads, one per stage, plus the audio callbacks and a monitor. Inference
  runs in native code; the models are shared in-process across sessions;
  there is no network hop to justify an event loop yet. MLX calls share one lock.
- Unbounded `queue.Queue` between stages. Raw speech, committed text and
  committed audio are never dropped. Speculative work (ASR runs on stale
  audio, provisional retranslations) is coalesced *by the consumer*, never by
  the queue. Every queue reports depth, oldest-item age and bytes, and the
  GUI and CLI show them.
- Rolling-window ASR with a pluggable `CommitmentPolicy` (LocalAgreement-n,
  endpoint-only, hybrid), and inference scheduling as a separate
  `InferencePolicy`. Retranslation-and-commit for MT with a pluggable
  `TranslationPolicy` (boundary, endpoint, wait-k). All policies are pure
  and unit-tested.
- Two *optional* capabilities on the ports (`WordTimestampASR`,
  `ContextualTranslator`), checked with `isinstance`; the three original
  ports are unchanged, so the offline pipeline and every M1 adapter still work.
- Messages carry stream id and per-producer sequence numbers, which are checked
  on receipt. A gap or a repeat is a `ProtocolError` and fails the session.

## Prediction

- With all stages faster than real time, queues stay near empty and lag is
  dominated by policy waits, not inference.
- With one stage slower than real time, lag and memory grow linearly and
  visibly. Nothing is lost, and the backlog drains once speech stops.
- LocalAgreement-2 commits most words about one inference interval after they
  are spoken.

## Consequences

- Overload shows up as lag, not as errors. That is acceptable for one local
  user who can see the queue meters. It is not acceptable for M4 (many
  sessions), where admission control and a degradation ladder must sit in front
  of these queues. The monitoring exists so that work has numbers to start from.
- A model call cannot be cancelled. Cancel latency is bounded by the longest
  single inference.
- Threads make the GUI test and the replay simulator straightforward. A later
  move to a server (roadmap M2's WebSocket) would put the network transport in
  front of the same session object, which takes a source and a sink.

## Outcome (first measurements, same day)

- Prediction 1 held on fakes. On real models it held for the models, but a
  term nobody predicted dominated: playback queueing, because the French
  output is longer than the English input (docs/streaming_design.md, finding 2).
- Prediction 2 held (tests with ASR at RTF 1.0 and slow TTS: no loss, backlog visible, then drained).
- Prediction 3 held: on real Parakeet the ASR commit lag p50 was about 0.8 s at a 450 ms interval.
- Unpredicted: input level. Quiet input delayed onsets by about 1 s and made Parakeet
  return nothing; an AGC front end was added.
