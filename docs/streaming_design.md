# Streaming design (M2)

How the streaming pipeline turns the batch cascade of M1 into a live
interpreter, and why it is built the way it is. Read it with the code open:
every section names the file that implements it.

- [1. The problem in one paragraph](#1-the-problem-in-one-paragraph)
- [2. Architecture](#2-architecture)
- [3. Why each thread exists](#3-why-each-thread-exists)
- [4. Queues: unbounded, monitored, never lossy](#4-queues-unbounded-monitored-never-lossy)
- [5. When each stage sends data downstream](#5-when-each-stage-sends-data-downstream)
- [6. Commitment policies and their trade-offs](#6-commitment-policies-and-their-trade-offs)
- [7. How latency is controlled](#7-how-latency-is-controlled)
- [8. How consistency is preserved](#8-how-consistency-is-preserved)
- [9. Lifecycle: start, stop, cancel, fail, restart](#9-lifecycle-start-stop-cancel-fail-restart)
- [10. Observability](#10-observability)
- [11. The GUI's threading contract](#11-the-guis-threading-contract)
- [12. Findings from running it](#12-findings-from-running-it)
- [13. Limitations and next steps](#13-limitations-and-next-steps)

## 1. The problem in one paragraph

The ports (`src/s2st/ports.py`) take one complete input and return one complete
output. Live speech has no "complete input": words arrive 32 ms at a time, the
speaker pauses mid-sentence, and the listener wants the translation before the
sentence ends. Yet speech that has been played cannot be taken back. So the
system's central question is the *commit point*: when does recognized text
stop being a guess, and when is a translation final enough to be spoken? Most
of what follows is machinery that lets several different answers to that
question be implemented, observed, and compared, on top of models that were
never designed for streaming.

## 2. Architecture

```mermaid
flowchart LR
    subgraph capture [audio thread]
        MIC[Microphone or WAV simulator]
    end
    subgraph workers [one thread per stage]
        VAD[VAD worker<br/>resample, AGC, Silero, Segmenter]
        ASR[ASR worker<br/>rolling window, InferencePolicy,<br/>CommitmentPolicy]
        MT[Translation worker<br/>retranslation, TranslationPolicy,<br/>context, conflict check]
        TTS[TTS worker<br/>PhrasePolicy, resample,<br/>catch-up time-stretch, fades]
        PB[Playback worker<br/>ordering, latency report]
    end
    subgraph device [audio thread]
        OUT[PlaybackBuffer to output device]
    end
    MIC -- AudioQueue --> VAD
    VAD -- SpeechFrameQueue --> ASR
    ASR -- TranscriptQueue --> MT
    MT -- TranslationQueue --> TTS
    TTS -- PlaybackQueue --> PB
    PB --> OUT
    workers -. events .-> BUS[(EventBus)]
    BUS -.-> GUI[GUI: EventPump, 30 Hz drain]
    BUS -.-> TEL[Telemetry and DecisionLog]
    MON[Monitor thread, 10 Hz] -. samples .-> TEL
```

| File | Role |
| --- | --- |
| `streaming/messages.py` | Immutable messages with stream id, sequence number, segment id, audio time, monotonic time |
| `streaming/queues.py` | `MonitoredQueue`: unbounded FIFO that reports depth, oldest-item age and bytes |
| `streaming/vad.py` | `SileroVAD` (ONNX, stateful), `EnergyVAD` (tests), `Segmenter` (pure state machine) |
| `streaming/frontend.py` | Input AGC, WSOLA time-stretch for catch-up |
| `streaming/recognizer.py` | Rolling-window recognition on a batch ASR |
| `streaming/policies/` | Pure policies: inference scheduling, ASR commit, translation commit, TTS phrasing |
| `streaming/workers.py` | The five worker threads |
| `streaming/session.py` | Queues, workers, source, sink, lifecycle |
| `streaming/engine.py` | Loads and warms models once, creates sessions |
| `streaming/telemetry.py` | Events, milestones, series, queue samples, decision log |
| `streaming/audio_io.py` | Microphone, WAV simulator, stateful resampler, playback buffer, sinks |
| `streaming/catalog.py` | Which language pairs the GUI may offer |
| `gui/` | PySide6 desktop app |

The offline `CascadePipeline` is untouched and still works. The streaming
pipeline uses the same three ports and the same registry. It adds two
optional capabilities (`WordTimestampASR`, `ContextualTranslator`) that
backends may implement and the pipeline uses if present.

### Sequence of one utterance

```mermaid
sequenceDiagram
    autonumber
    participant Mic as Capture (audio thread)
    participant V as VAD worker
    participant A as ASR worker
    participant T as Translation worker
    participant S as TTS worker
    participant P as Playback

    Mic->>V: AudioChunk (32 ms, seq n)
    Note over V: AGC, Silero p > 0.5 for 200 ms
    V->>A: SpeechStart (pre-roll 300 ms)
    V->>A: SpeechAudio per 32 ms frame, while speaking
    loop every adaptive interval (about 450 ms)
        A->>A: transcribe(buffer) gives hypothesis h_k
        Note over A: LocalAgreement-2: commit LCP(h_k-1, h_k)
        A-->>A: partial: provisional tail (GUI only)
        A->>T: TranscriptCommit("the UN also hopes to")
    end
    T-->>T: retranslate pending source (GUI only)
    Note over T: clause end, or deadline and stable translation
    T->>S: TranslationCommit("L'ONU espère également…")
    Note over S: phrase boundary reached
    S->>P: SynthesizedAudio (resampled, faded, maybe sped up)
    P->>P: prebuffer 120 ms, then play
    V->>A: SpeechEnd(silence) after 350 ms pause
    A->>T: TranscriptCommit(rest, endpoint=silence)
    T->>S: TranslationCommit(rest, utterance_end)
    S->>P: SynthesizedAudio(rest)
```

## 3. Why each thread exists

| Thread | Why it is separate |
| --- | --- |
| Capture callback (PortAudio's) | Must return within the block period (32 ms) or the device drops audio. It copies the block, stamps it, enqueues it. Nothing else. |
| VAD | Silero takes 0.07 ms per 32 ms frame (measured on this Mac), so it could share a thread with ASR. It does not, because ASR inference takes 50 to 500 ms; during that time VAD keeps segmenting and onset/endpoint detection stays on time. |
| ASR | The heaviest repeated computation. Owns the rolling buffer and the hypotheses. |
| Translation | Runs both commit translations and provisional retranslations. While it translates, ASR keeps listening. |
| TTS | Synthesis of a phrase takes 0.3 to 1 s. While it runs, the next phrase is being translated. |
| Playback worker | Moves audio into the device buffer and turns the device's "started playing chunk X" reports into latency measurements and GUI events. The device callback must not publish events. |
| Playback callback (PortAudio's) | Reads a fixed block from `PlaybackBuffer`. Never blocks. |
| Monitor | Samples queue depths, ages and memory at 10 Hz, publishes a metrics event at 5 Hz. |

The runtimes used (MLX, PyTorch, ONNX Runtime, numpy) do their heavy work in
native code, which releases the GIL for most of an inference, so stages can
overlap. The GUI responsiveness test below is the evidence that the Python
side is not the bottleneck. Threads, not processes, because the models are loaded once and shared across sessions
in one process, and the per-message work outside inference is tiny.

One constraint crosses threads: MLX models share one Metal command queue, and
two threads in MLX inference at once abort the process (found in M1). Every
MLX backend therefore takes one process-wide lock (`streaming/runtime.py`).
With the recommended configs only ASR is on MLX, so the lock is uncontended.

## 4. Queues: unbounded, monitored, never lossy

`queue.Queue(maxsize=0)` between every pair of stages. This is a deliberate
choice (ADR 0003), and it reverses the roadmap's "no unbounded queue
anywhere":

- **What a bound would do here.** A full queue must block the producer or drop
  something. The capture callback cannot block. Dropping raw speech, committed
  text or committed audio loses content the user said. Dropping *speculative*
  work is fine, and it happens, but by coalescing inside the consumer, not by
  bounding the queue (below).
- **What the unbounded queue costs.** A stage slower than real time turns into
  growing lag and memory rather than an error. So the cost is made visible:
  `MonitoredQueue` reports depth, age of the oldest item, and bytes of audio
  held. The GUI shows them, and the CLI summary prints their maxima. The test
  `test_slow_asr_builds_a_backlog_that_is_monitored_and_fully_drained` runs
  ASR at RTF 1.0 and checks the backlog is visible and then fully drained, with nothing lost.

**Coalescing instead of dropping.** Two places produce speculative work that
can become obsolete:

- ASR: if the input queue has a backlog, `AdaptiveIntervalPolicy` refuses to
  run, the worker consumes the queued audio first, and the next inference runs
  once on all of it. A replay faster than real time therefore runs about 10 ASR
  inferences instead of 40 (`test_fast_replay_coalesces_inference_but_loses_nothing`).
- Translation: a provisional retranslation is skipped if a newer commit is
  already queued (`mt_provisional_skipped` counter).

Nothing committed is ever coalesced away. Speculative work is the only kind that is.

## 5. When each stage sends data downstream

| Stage | Emits | When |
| --- | --- | --- |
| Capture | `AudioChunk` | every device block (32 ms) |
| VAD | `SpeechStart` | after `min_speech_ms` (200) of speech frames, with `pre_roll_ms` (300) of earlier audio |
| VAD | `SpeechAudio` | every speech frame, immediately; frames of a pause are held until it is known whether speech resumes (then forwarded) or the segment ends (then `trailing_pad_ms` (100) of them is forwarded) |
| VAD | `SpeechEnd` | after `end_of_speech_ms` (350) of silence; or `MAX_LENGTH` near `max_segment_s` (15 s), at the first quiet frame in the last `split_search_s`, followed by `SpeechStart(continuation=True)` |
| ASR | `TranscriptCommit` | when the commitment policy commits a non-empty prefix; always at a segment end (possibly with no words, to tell translation the speaker paused) |
| Translation | `TranslationCommit` | when the translation policy picks a commit unit (section 6) |
| TTS | `SynthesizedAudio` | when the phrase policy closes a phrase |
| Playback | (device) | prebuffer reached, or the first chunk waited `prebuffer_ms` |

## 6. Commitment policies and their trade-offs

Two decisions, kept apart on purpose:

- **Inference policy:** when to run ASR (`AdaptiveIntervalPolicy`). The interval is
  `clamp(cost / target_load, min_interval, max_interval)`: if one run takes 300
  ms and `target_load` is 0.6, the next one waits 500 ms. ASR then never takes
  more than about 60 % of wall time, and MT and TTS keep room on the same machine.
- **Commitment policy:** which recognized words become final. A pure function
  of `HypothesisState` (recent hypotheses, when each word was first seen,
  buffer end, endpoint) returning a `CommitDecision` (what to commit, what
  stays pending, why, details). It returns a decision value, not a boolean,
  so the decision log can show *why*.

### ASR commitment (`policies/asr.py`)

| Policy | Rule | Strength | Weakness |
| --- | --- | --- | --- |
| `endpoint` | commit at VAD pauses only | sees the whole utterance: best accuracy | latency = utterance length + pause; nothing is committed during long speech except at the 15 s split |
| `local_agreement` (n) | commit the longest common prefix of the last n hypotheses (whisper_streaming's LocalAgreement) | simple, model-agnostic, no confidence needed; robust to the hallucinated tails a model produces on cut audio | waits at least one more inference interval than the word itself; a word the model keeps alternating on stalls everything after it |
| `hybrid` (default) | LocalAgreement-n, plus: a sentence-final word that was agreed is committed even below `min_commit_words`; a word seen in at least 2 hypotheses and older than `max_wait_ms` is committed with agreement relaxed to 2 (never a word seen only once); everything at an endpoint | bounds the stall of LA-3 without committing guesses | one more knob to tune |

Why LocalAgreement and not a confidence threshold: no backend behind the ASR
port exposes a calibrated per-word confidence. The hybrid policy uses
everything that *is* available: agreement, punctuation, time, endpoints. An
`unstable_tail_ms` guard (Quality profile: 300 ms) additionally refuses to
commit words ending close to the buffer end, where the acoustic evidence is partial.

**SimulStreaming versus Whisper-Streaming.** SimulStreaming (ufal) replaces
LocalAgreement with AlignAtt: it decodes once per chunk and stops emitting
tokens when Whisper's cross-attention points into the last frames of audio,
so it needs no repeated decoding and no second hypothesis. That requires
access to the decoder's attention during generation. None of the backends here
expose it through the port (Parakeet is a transducer with no cross-attention
at all), so AlignAtt is not implemented. It would be a new optional capability
on the ASR port plus a policy. LocalAgreement needs nothing from the model,
which is why it is the baseline here.

**Rolling window.** The recognizer (`recognizer.py`) keeps the current
segment's audio and re-transcribes all of it each time. With word timestamps
(`WordTimestampASR`, implemented by `mlx_stt` for Parakeet and Whisper and by
the tone fake), it drops from each new hypothesis the words that end before
the committed frontier, removes an n-gram that repeats the committed tail,
and trims the buffer once it is longer than `buffer_trim_s` (10 s) at a
committed word (a sentence end if one is recent), keeping `keep_context_s`
(1 s) of committed audio as acoustic context. Without timestamps it falls
back to counting words, never trims mid-segment, and relies on the VAD's 15 s
split to bound the buffer.

### Translation commitment (`policies/translation.py`)

The translators are batch models. The pipeline does not claim simultaneous MT.
It does **retranslation-and-commit**: committed ASR words accumulate as
*pending source*. Each time it grows, the pending text is translated
provisionally (shown in grey, never spoken). The policy then picks a
*commit unit*, a leading run of pending words, which is translated once more,
alone (with the previous committed pairs as context when the backend
implements `ContextualTranslator`; Hy-MT3 does, through the "background
information" prompt from its model card). That translation becomes immutable.

| Policy | Commits | Trade-off |
| --- | --- | --- |
| `endpoint` | at pauses (and a hard deadline) | best quality, most lag |
| `boundary` (default) | at sentence ends; at clause punctuation once `min_words` are pending; at pauses. Past `max_wait_ms` it commits only if the provisional translations have stopped changing (target-prefix stability), else it waits, up to `hard_max_wait_ms` | commits at points where a batch model's output is self-contained |
| `wait_k` | everything except the last k source words, at every step | low and regular lag; suffers on reordering pairs, because the verb a clause needs may be among the k words held back (the fake benchmark shows it, with a reordering fake translator) |

A deadline cut (no boundary) keeps `deadline_lookahead` (2) words pending, so
a unit never ends on a dangling "with the". The next unit's capital letter is
lowered when it continues an unfinished sentence (`continuation_case`).

**Conflicts.** Committed target text is immutable. Two conflicts can still arise:

- a context-aware translator repeats the end of the previous commit:
  `remove_overlap` drops a repeated n-gram (2+ words) and logs a `conflict`
  decision;
- the translation of a non-empty source is empty: logged as a `warning`,
  never silently skipped.

A provisional translation that differs from the eventual commit is not a
conflict: provisional text is never spoken.

### TTS phrasing (`policies/tts.py`)

Synthesize at punctuation, or at the end of a translated segment, once a
phrase has `min_words`; cut runs longer than `max_words` at their last comma;
flush whatever is pending at `max_wait_ms` and at pauses. Unspaced scripts
(Japanese, Chinese) count characters, with thresholds scaled by 3.

### Speculative turns (`turn.*`, `streaming/turn.py`)

Off by default. Turn it on with `--speculate` on the CLI, "Speculative turns" in the GUI, or
`--set turn.speculate=true`. ADR 0004 records the design choice.

The end of every utterance used to pay for the whole cascade *after* the pause:
`end_of_speech_ms` of silence, then the final ASR decode, MT, and TTS, one
after the other. Speculative turns start that work at a shorter pause and
play it only once the turn is known to be over:

```mermaid
sequenceDiagram
    participant V as VAD (+ Smart Turn)
    participant A as ASR
    participant T as Translation
    participant S as TTS
    participant P as Playback
    Note over V: pause reaches speculate_after_ms (200)
    V->>A: pad audio, then TurnCandidate(turn 7, P(complete))
    A->>T: SpeculativeTranscript (finalize, not committed)
    T->>S: SpeculativeTranslation (translated, cached)
    Note over S: phrases synthesized, cached
    alt turn confirmed (Smart Turn says complete, or the silence lasts)
        V->>A: SpeechEnd(turn 7)
        A->>T: TranscriptCommit (no second decode)
        T->>S: TranslationCommit (cache hit, no MT call)
        S->>P: SynthesizedAudio (cache hit, no TTS call)
    else speech resumes
        V->>A: TurnResumed(turn 7), then the rest of the pause audio and new speech
        Note over A,S: speculative results are never committed: they age out of the caches
    end
```

**When a turn ends.** At `speculate_after_ms` of pause, the segmenter asks
Smart Turn (pipecat-ai/smart-turn-v3.2, an 8 MB int8 ONNX model, about 10 ms
on CPU, 23 languages) whether the turn is complete. It sends Smart Turn the
turn's audio from its onset, at most the last 8 s:

| Smart Turn says | The segment ends | Speculation pays |
| --- | --- | --- |
| complete (P ≥ `complete_threshold`, 0.5) | now, at 200 ms instead of 350 | through the earlier end. Downstream sees the `SpeechEnd` right behind the candidate and skips the redundant speculative pass |
| incomplete | after `incomplete_end_ms` (1000) of silence, unless speech resumes | fully. ASR, MT and TTS finish during the wait, and the turn plays as soon as it is confirmed |
| (no detector, `--no-smart-turn`) | after `end_of_speech_ms` as before | for the 150 ms between the candidate and the end |

**Why it cannot change what is said: a memo cache, not a second path.**
Speculative messages never become commits. Each stage replays its own commit
logic on a copy of its state (the same policy, the same units, the same MT
context) and caches the result of each model call, keyed by the call's exact
input. The ASR's speculative decode is an ordinary hypothesis that `finalize`
reuses when no audio arrived since. MT caches `(source, context) →
translation`, and TTS caches `phrase → audio`. The normal commit path then
asks the cache before calling a model. A hit is what the call would have
returned for that input. So speculation changes *when* a result is ready,
never *what* is committed, and every invariant of section 8 holds. A miss
(the turn resumed, or the units turned out different) just leaves entries to
age out of a 16-entry cache. Nothing is ever played from a lost turn, because
only commits reach playback. `test_speculation_does_not_change_what_is_said`
checks this.

**Not wasting work on a lost turn.** Before each speculative model call,
a stage checks two things:

- whether anything is queued behind the speculative message. That is either
  the confirming commit, which does the same work at once, or resumed speech;
- `ctx.turn_live(turn_id)`, which the VAD clears when it emits `TurnResumed`.

A call that has already started cannot be interrupted (section 9). The worst
case is one wasted MT or TTS call that delays the next real commit.

**No audio is lost or sent twice.** At the candidate, the trailing pad is
forwarded early, so the ASR's buffer is final. If the turn ends, `SpeechEnd`
adds no audio. If speech resumes, only the pause frames after the pad are
forwarded, after `TurnResumed`. The segmenter tests check frame-index
contiguity for all three outcomes. A forced split (`max_segment_s`) waits
for an open turn to resolve unless the segment has reached its hard maximum.

Telemetry: `turn_candidates`, `turn_confirmed` (`_by_detector`), `turn_extended`,
`turn_resumed`, `{asr,mt,tts}_speculation*` (runs, hits, skipped, abandoned),
`playback_speculative_chunks`, `smart_turn_inference_s`, `smart_turn_probability`,
and `turn_end_to_playback_s`: the time from the last source word of a turn to the
start of its last played chunk. That last metric is the one speculation is meant to shorten.

### Profiles

`streaming/config.py`. Balanced is the default; the others move every
latency knob in the same direction.

| Setting | Fast | Balanced | Quality |
| --- | --- | --- | --- |
| `vad.end_of_speech_ms` | 250 | 350 | 550 |
| `vad.pre_roll_ms` | 200 | 300 | 300 |
| `asr.min_interval_ms` | 300 | 450 | 700 |
| `asr.agreement` | 2 | 2 | 3 |
| `asr.max_wait_ms` | 1500 | 2500 | 4000 |
| `asr.unstable_tail_ms` | 0 | 0 | 300 |
| `mt.min_words` | 2 | 3 | 5 |
| `mt.commit_on_comma` | yes | yes | no |
| `mt.max_wait_ms` / `hard_max_wait_ms` | 1500 / 3000 | 2500 / 5000 | 4500 / 8000 |
| `mt.stable_translations` | 1 | 2 | 2 |
| `tts.min_words` / `max_wait_ms` | 2 / 700 | 3 / 1200 | 4 / 2000 |
| `playback.prebuffer_ms` | 60 | 120 | 200 |

Unchanged in all three: VAD threshold 0.5, min speech 200 ms, trailing pad
100 ms, max segment 15 s, AGC on, catch-up up to 1.25x. Every value is a
starting point for measurement, not a known optimum. Override any of them
with `--set key=value` on the CLI or in the GUI's advanced panel.

## 7. How latency is controlled

Where the time goes, from a word being spoken to its translation playing:

1. **Onset confirmation** (VAD, `min_speech_ms`, about 0.22 s measured). Paid once per segment.
2. **Commit lag** (ASR): the word must appear in two consecutive hypotheses,
   about one inference interval after it was spoken, plus the inference time.
   Measured p50: about 0.8 s (`asr_commit_lag_s`).
3. **Policy wait** (translation): until a boundary, a pause or the deadline.
   The largest and most variable term (`mt_commit_wait_s`, p50 about 1.2 s).
4. **Inference** for MT (about 0.35 s) and TTS (about 0.7 s), which overlap with steps 1 to 3 of later words.
5. **Playback queueing**: if earlier audio is still playing, a new phrase waits.

Control levers: the inference interval adapts to measured cost; the policies'
deadlines bound steps 2 and 3; coalescing keeps a slow ASR from falling
further behind; catch-up time-stretch (WSOLA, pitch preserved, up to 1.25x
by default) shortens step 5 when audio piles up. It engages above 1.5 s of
backlog and reaches its maximum at 6 s.

Step 5 is the one a cascade cannot fully control. When the translated speech
is longer than the source speech (French is wordier than English, and the
TTS speaks at its own rate), playback falls behind during continuous speech
and catches up only in pauses. See the findings below.

## 8. How consistency is preserved

- **Order.** One thread per stage and FIFO queues: order is preserved by
  construction. Nothing is ever reordered, so no stage needs a reorder buffer.
- **No loss, no duplicates.** Every message carries a per-producer `seq`; each
  worker checks `seq == expected` and fails the session with a `ProtocolError`
  on a gap or a repeat (`test_protocol_error_on_a_lost_message`). Stream ids
  are checked the same way, so a message from a previous session cannot leak into the next.
- **Committed means immutable.** The recognizer only ever appends to
  `committed`; the policy must return a prefix of the current hypothesis,
  checked at runtime. A model that later revises a committed word changes
  nothing downstream (`test_revisions_are_not_committed_and_commits_are_never_rewritten`).
  Audio times of committed words are forced monotonic.
- **No dropped speech at boundaries.** The segmenter forwards held pause frames
  before a split and pads the last partial frame at EOS; the tests check the
  forwarded frame indices are contiguous across 10 s of forced splits.
- **Immutability of messages.** Frozen dataclasses; numpy arrays made read-only
  before they are queued.
- **End-to-end check.** `test_every_word_arrives_once_in_order_and_is_played`:
  32 words in, the same 32 committed, translated and played, once each, in order.

## 9. Lifecycle: start, stop, cancel, fail, restart

- **Models live longer than sessions.** `StreamingEngine.load()` builds the
  backends through the registry, then warms each one up with a throwaway call
  (Metal kernel compilation, allocator growth, and an early check that the
  language pair is supported: `test_unsupported_language_pair_fails_at_load_not_mid_session`).
  Sessions reuse them. Restarting costs a few threads, not a model load
  (`test_engine_restarts_sessions_without_reloading_models`). Switching pairs
  loads only what differs and releases what is no longer used.
- **Stop (graceful).** The source stops, `EndOfStream(STOP)` enters the
  AudioQueue, and each worker *flushes* (VAD closes the open segment, ASR
  finalizes, translation commits all pending, TTS synthesizes all pending,
  playback plays out) and then forwards EOS. Joining the last worker proves
  every earlier one finished. Everything the user said before pressing Stop is
  translated and played (`test_stop_mid_stream_flushes_what_was_said`).
- **Cancel (abort).** A shared event is set. Workers drop their backlog
  (counted, and reported as a `discarded` decision, never silently) and the
  playback buffer is cleared. A model call already running cannot be
  interrupted, because the ports are synchronous; its result is dropped.
  `cancel()` returns in under 0.1 s even with a slow model (tested).
- **Failure.** An exception in a worker is published once as an `error` event
  with its traceback. The session is cancelled, and the worker forwards
  `EOS(ERROR)` so stages below it exit too. Every thread exits
  (`test_a_worker_exception_fails_the_session_and_every_thread_exits`).
- **VAD state** is reset at the start of every session (`vad.reset()` in the
  VAD worker's constructor), as are the AGC and the segmenter, which are per session.

## 10. Observability

Two clocks, never mixed: **audio time** (seconds since the session's first
sample; deterministic) and **monotonic wall time** (`time.monotonic()`). The
bridge is the capture anchor: the wall time at which audio time 0 was
captured. For a microphone or the real-time simulator, `wall(t) = anchor + t`.
For a faster-than-real-time replay that is false, and every latency that needs
it is reported as `n/a`, not as a wrong number.

Latency is always a difference of two instants on the path of one piece of
content, never a sum of stage durations. The stages overlap, so a sum would count the same time twice:

| Metric | From | To |
| --- | --- | --- |
| `vad_onset_detection_s` | wall time of the first speech frame | `SpeechStart` created |
| `asr_commit_lag_s` | wall time of a word's end | its commit |
| `mt_commit_wait_s` | first pending source word arrived | translation committed |
| `first_word_to_playback_s` | first source word of a chunk spoken | chunk starts playing |
| `source_to_playback_s` | last source word of a chunk spoken | chunk starts playing |
| `tts_to_playback_s` | audio synthesized | starts playing (playback queueing) |
| `first_*_after_onset_s` | first speech onset | first partial / commit / translation / synthesis / playback |
| `queue_wait_<queue>_s` | enqueued | dequeued |

Also: per-stage inference durations, RTF (busy time per second of audio),
utilization (busy time per wall second), queue depth / oldest age / bytes
sampled at 10 Hz, playback buffer level, underruns (buffer ran dry while more
committed audio was on its way), memory (RSS), catch-up rate.

Debug mode (`--debug`, or "Show commit decisions" in the GUI) logs every
commit decision with its reason and details: what was committed, what stayed
pending, how many words agreed, why the translation waited. `--events
file.jsonl` writes every event as JSON lines.

## 11. The GUI's threading contract

`gui/app.py`. The GUI thread never runs a model, never joins a thread, and never
reads weights from disk.

- Model loading runs on a loader thread; its progress and result come back as
  Qt signals, which Qt delivers on the GUI thread (queued connections).
- `session.start()` and `session.wait()` run on a helper thread; Stop and
  Abort call the non-blocking `stop()` / `cancel()`.
- Worker events go into `EventPump`, a deque appended to from any thread. A
  30 Hz timer drains it on the GUI thread and coalesces partial hypotheses, so
  a burst of events costs one repaint.
- The level meter and metrics are pulled by timers, not pushed per audio block.
- Transcript views update only their tail: committed text is appended once,
  the provisional tail is replaced in place, and the view follows new text
  only when the user is already at the bottom.
- Language, model and device selectors are disabled while a load or a session
  is in flight, so a session never mixes state from two pairs, and the engine
  refuses `load()` while a session runs.

`test_session_runs_ui_stays_responsive_and_inputs_are_locked` measures it.
It runs a session with fakes slowed to 60 % of real time and checks that a
10 ms GUI timer never stalls for more than 250 ms. On this Mac the worst
stall was 19 ms over 1,706 timer ticks.

## 12. Findings from running it

Recorded as they happened. The roadmap's habit: predict, run, compare.

1. **Quiet input broke onset detection and the first words.** The English
   FLEURS clips peak at -40 dBFS (some Japanese ones clip at 0 dBFS). On
   them Silero reported 0.2 to 0.4 for clear speech, so onset was confirmed
   about a second late. The ASR window then started mid-word, and Parakeet
   returned *nothing* for windows of up to 2.4 s that start abruptly in quiet
   speech. Result: no commit for 4 s, and the first words lost ("And also
   hopes…" instead of "The UN also hopes…"). An input AGC (`frontend.py`)
   fixed both: first commit 4.1 s to 1.7 s after onset, first words correct.
2. **Lag accumulates when the translation is longer than the source.** On
   three consecutive English sentences into French, `source_to_playback` grew
   from 3 s to 14 s; `tts_to_playback` showed the audio was waiting in the
   playback buffer, not in any model. Catch-up time-stretch (up to 1.25x)
   brought p95 from 13.8 s to 7.9 s on the same input. It still grows during
   continuous speech: a cascade that speaks at its own natural rate cannot
   keep pace with a faster speaker. See limitations.
3. **The lag metric itself was misleading at first.** Measured only from the
   *last* source word of each played chunk, the endpoint-only policy looked
   best (its chunks end right before a pause) although its first word waited
   9 s. The benchmark now reports lag from the first and from the last source word of each chunk.
4. **Phrase boundaries must follow translation boundaries.** The TTS policy
   first cut a long translated segment at `max_words`, and its 3-word remainder
   then waited for the *next* commit, 5 s later. A translation commit's end is
   now a phrase boundary.
5. **Deadline cuts need look-ahead.** A deadline commit ending on "…cope with
   the" produced a fragment translation and a capitalized next fragment
   ("S'adapter aux impacts."). Keeping two words back and lowering a
   continuation's capital fixed both on the same input.

6. **Speculative turns are not visible behind a playback backlog.** On 5 en→fr
   FLEURS sentences, Smart Turn rated every pause complete (P ≈ 0.99), so
   turns ended at 200 ms instead of 350. Yet `turn_end_to_playback_s` stayed
   about 5.3 s with or without speculation: the audio waited behind earlier
   French speech (finding 2). Smart Turn took 42 ms per call on this Mac, not
   the 10 ms advertised, which is more than one VAD frame. On fake models,
   where nothing is queued, a turn that Smart Turn extends plays 25 ms after
   it is confirmed (`test_after_an_incomplete_verdict_the_confirmed_turn_plays_at_once`).

The benchmark numbers (fake and real) are in
[`streaming-benchmark.md`](streaming-benchmark.md).

## 13. Limitations and next steps

- **No acoustic echo cancellation.** Headphones are the baseline. "Speaker
  mode" raises the VAD threshold while translated audio plays: it still
  captures everything the user says, but quiet user speech during playback may
  be missed, and loud echo may still be transcribed. Real AEC needs the
  playback signal as a reference, aligned with the capture clock (for example,
  macOS voice processing I/O). Not implemented.
- **Output rate versus input rate** (finding 2). The remaining options are TTS
  backends with a speed parameter driven by backlog, shorter translations
  (asking the MT for a concise rendering), or dropping provisional-to-commit
  latency. Each one trades away something.
- **No native incremental ASR.** Every inference re-decodes the whole window.
  With Parakeet that is cheap (0.05 s for a 3 s window), so the rolling window
  costs little here. With Whisper-large it would not be cheap.
- **Sentence-level retranslation only.** No prefix-to-prefix (simultaneous)
  MT model is used. Wait-k is a segment-level approximation.
- **Model calls cannot be interrupted.** Cancel waits for the current call to
  return (bounded by the longest single inference).
- **No automatic source-language detection.** Parakeet reports no language;
  the translators need one.
- **Unbounded queues need a watchdog in production.** They are monitored and
  visible, but nothing acts on them yet. M4's admission control and
  degradation ladder are where that belongs.
