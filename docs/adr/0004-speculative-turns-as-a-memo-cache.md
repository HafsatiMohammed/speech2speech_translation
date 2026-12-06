# 0004. Speculate on turn ends through a memo cache on the commit path, gated by Smart Turn

- Status: proposed
- Date: 2026-12-06
- Milestone: M2 (latency)

## Context

At the end of every utterance the cascade starts only after the VAD has
heard `end_of_speech_ms` (350 ms) of silence. Then the final ASR decode, MT
(about 0.35 s) and TTS (about 0.7 s) run one after the other. Silence alone
also cannot tell a finished sentence from a speaker who pauses mid-thought.
The Hugging Face speech-to-speech pipeline answers both with Smart Turn
(pipecat-ai/smart-turn-v3), which classifies turn completion from audio, and
with speculative work that starts before the turn is known to be over.

Constraint from ADR 0003: committed text and audio are immutable. The protocol
has no gaps and no duplicates. Speech that has played cannot be taken back.

## Options

1. **A parallel speculative path.** Speculative messages flow down to
   playback, which holds them and plays or discards them on a later
   confirm/cancel message. Every stage needs a second set of state that must be
   rolled back or merged. The order and no-duplicate guarantees would have to
   be re-proven for two interleaved paths.
2. **Memo cache on the commit path (chosen).** Speculative messages stop at
   TTS. Each stage replays its own commit logic on a copy of its state and
   caches each model result, keyed by the exact model input. The real commit
   path then asks the cache before calling a model. Playback never sees
   anything speculative.
3. **A turn-based mode** (speak nothing until the turn ends, as in a voice
   agent). The user rejected it in favour of the hybrid: incremental commits
   during long speech, speculation only on the tail at pauses.
4. **Doing nothing.**

## Decision

Option 2. Off by default (`turn.speculate`). Smart Turn v3.2 (CPU int8 ONNX,
with a numpy Whisper front end) is asked once per pause at
`speculate_after_ms` (200 ms):

- "complete" ends the segment at once;
- "incomplete" extends the pause needed to `incomplete_end_ms` (1000 ms),
  during which ASR, MT and TTS finish ahead of time;
- speech that resumes loses the turn.

## Prediction

- Committed and played words are identical with speculation on and off.
  This is tested on fake models.
- On real models, the median `turn_end_to_playback_s` drops by at least the
  150 ms of the shorter endpoint. Turns that Smart Turn extends play within
  0.15 s of being confirmed (tested on fakes: 25 ms).
- Smart Turn adds about 10 ms per pause on the VAD thread.

## Consequences

- Any new commit-path model call must go through its stage's cache to benefit,
  and must key the cache on *everything* the call depends on (MT context included).
- A miss costs real compute: one MT or TTS call that can delay the next real
  commit. The `*_speculation_abandoned` / `turn_resumed` counters show how often.
- An "incomplete" verdict makes a pause up to 1 s longer before the turn ends.
  This is the right trade when the detector is right (about 94 % for English and French on
  its own benchmark). When it is wrong, the turn's end waits up to 1 s more (playback itself
  is immediate once confirmed).
- `turn.complete_threshold` is the knob for "play only when sure": raise it to
  confirm early only on high confidence.

## Outcome (fill in later)

First real-model run (2026-12-06): en→fr recommended config, 5 FLEURS sentences
with 1.2 s gaps, replayed in real time. Three variants: speculation off, on and
confirmed by silence only, and on with Smart Turn.

- Smart Turn rated every pause complete (mean P = 0.99). That is right for
  these inputs, which are whole read sentences. So every turn ended at 200 ms,
  and the downstream speculative passes were correctly skipped.
- `smart_turn_inference_s` p50 was **42 ms**, not the 10 ms predicted. One call
  per pause on the VAD thread is longer than a 32 ms frame, so the VAD falls
  briefly behind and catches up.
- `turn_end_to_playback_s` p50: 5.31 s (off), 6.53 s (silence only), 5.33 s
  (Smart Turn). Not significant. On this en→fr input the end-to-playback lag is
  dominated by the playback backlog (streaming_design.md, finding 2), not by
  the 0.15 to 1 s that speculation can save. The prediction is **not yet
  tested** on real models. It needs an input where the backlog does not
  dominate (short turns, real pauses mid-thought), or a metric that ends at
  synthesis rather than at playback.
