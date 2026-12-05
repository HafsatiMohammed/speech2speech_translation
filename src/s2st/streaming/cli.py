"""`s2st stream`: the streaming pipeline from the command line.

    s2st stream --config configs/recommended/en-fr.yaml                 # microphone -> speakers
    s2st stream --config configs/fake_streaming.yaml --input in.wav --output heard.wav
    s2st stream --config ... --input in.wav --profile fast --set asr.agreement=3 --debug

With --input the file is replayed at real-time pace (the simulator), so
latencies are those a live speaker would get. --fast-replay feeds it as fast as
possible instead: useful for throughput, meaningless for latency (reported as n/a).
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from s2st.audio import save_wav
from s2st.config import load_config
from s2st.streaming.config import Profile, profile_config
from s2st.streaming.messages import Event
from s2st.streaming.telemetry import DecisionLog, EventBus
from s2st.types import Audio


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("stream", help="streaming translation: microphone or real-time file replay")
    p.add_argument("--config", required=True, help="pipeline YAML config (models and languages)")
    p.add_argument("--input", help="replay this audio file instead of the microphone")
    p.add_argument("--output", help="write what the listener heard (with its silences) to this wav")
    p.add_argument("--profile", default="balanced", choices=[x.value for x in Profile])
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a streaming setting, e.g. --set asr.agreement=3 (repeatable)",
    )
    p.add_argument("--fast-replay", action="store_true", help="feed --input as fast as possible")
    p.add_argument("--speed", type=float, default=1.0, help="replay speed factor for --input")
    p.add_argument("--vad", default="silero", choices=["silero", "energy"])
    p.add_argument("--input-device", help="microphone index or name (see --list-devices)")
    p.add_argument("--output-device", help="output device index or name")
    p.add_argument("--list-devices", action="store_true", help="print audio devices and exit")
    p.add_argument(
        "--debug", action="store_true", help="log every commit decision, not only commits"
    )
    p.add_argument("--events", help="write every event as JSON lines to this file")
    p.add_argument("--summary", help="write the telemetry summary as JSON to this file")
    p.add_argument("--quiet", action="store_true", help="no live transcript, summary only")
    p.add_argument(
        "--speculate",
        action="store_true",
        help="speculative turns: translate and synthesize the end of an utterance at a short "
        "pause, play it once Smart Turn (or the silence) confirms the turn is over",
    )
    p.add_argument(
        "--no-smart-turn",
        action="store_true",
        help="with --speculate: confirm turns by silence only (do not load Smart Turn)",
    )


def parse_overrides(items: list[str]) -> dict[str, Any]:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set wants KEY=VALUE, got {item!r}")
        out[key.strip()] = yaml.safe_load(value)
    return out


def _device(value: str | None) -> int | str | None:
    if value is None:
        return None
    return int(value) if value.isdigit() else value


class _Printer:
    """Live console view: committed text as it arrives, provisional text on one rewritten line."""

    def __init__(self, quiet: bool) -> None:
        self.quiet = quiet
        self._lock = threading.Lock()
        self.t0 = time.monotonic()

    def __call__(self, e: Event) -> None:
        if self.quiet and e.kind != "error":
            return
        t = f"{e.at_s - self.t0:7.2f}s"
        d = e.data
        line = None
        if e.kind == "transcript_commit" and d.get("text"):
            line = f"{t}  ASR   ✔ {d['text']}   [{d['reason']}]"
        elif e.kind == "translation_commit":
            line = f"{t}  MT    ✔ {d['text']}   [{d['reason']}]"
        elif e.kind == "playback_start":
            lag = f"lag {d['lag_s']:.2f}s" if d.get("lag_s") is not None else ""
            line = f"{t}  PLAY  ▶ {d['text']}   {lag}"
        elif e.kind == "speech_start":
            line = f"{t}  VAD   speech{' (continued)' if d.get('continuation') else ''}"
        elif e.kind == "speech_end":
            line = f"{t}  VAD   end ({d['reason']})"
        elif e.kind == "decision" and d.get("action") in ("conflict", "warning", "discarded"):
            line = f"{t}  {e.stage.value.upper():5} ! {d['action']}: {d['reason']}"
        elif e.kind == "error":
            line = f"{t}  ERROR in {e.stage.value}: {d['message']}\n{d.get('traceback', '')}"
        if line:
            with self._lock:
                print(line, flush=True)


def _fmt(v: float | None, unit: str = "s") -> str:
    return "n/a" if v is None else f"{v:.3f}{unit}"


def print_summary(summary: dict[str, Any]) -> None:
    print("\n=== streaming summary ===")
    print(
        f"wall {summary['wall_s']:.2f}s, audio in {summary['audio_in_s']:.2f}s, "
        f"realtime source: {summary['realtime']}"
    )
    print("\nfirst ... after the first speech onset:")
    for k, v in summary["milestones_after_first_onset"].items():
        print(f"  {k.replace('_after_onset_s', ''):<28}{_fmt(v)}")
    print("\nseries (p50 / p95 / max, n):")
    for k, v in summary["series"].items():
        if k.startswith("queue_wait") and (v["max"] or 0) < 0.001:
            continue
        print(f"  {k:<28}{_fmt(v['p50'])} / {_fmt(v['p95'])} / {_fmt(v['max'])}  n={v['n']}")
    print(
        "\nper-stage RTF (busy time per second of audio):",
        {k: (round(v, 3) if v is not None else None) for k, v in summary["rtf"].items()},
    )
    print(
        "queue maxima:",
        {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in summary["queues_max"].items()},
    )
    c = summary["counters"]
    print(
        f"underruns {int(c.get('playback_underruns', 0))}, "
        f"segments {int(c.get('speech_segments', 0))}, "
        f"ASR runs {int(c.get('asr_runs', 0))}, MT commits {int(c.get('mt_commits', 0))}, "
        f"TTS phrases {int(c.get('tts_phrases', 0))}, "
        f"memory max {_fmt(summary['memory_mb_max'], ' MB')}"
    )
    if c.get("turn_candidates"):
        print(
            f"speculative turns: {int(c['turn_candidates'])} started, "
            f"{int(c.get('turn_confirmed', 0))} confirmed "
            f"({int(c.get('turn_confirmed_by_detector', 0))} early by Smart Turn, "
            f"{int(c.get('turn_extended', 0))} extended as incomplete), "
            f"{int(c.get('turn_resumed', 0))} lost; reused: "
            f"MT {int(c.get('mt_speculation_hits', 0))}, "
            f"TTS {int(c.get('tts_speculation_hits', 0))}"
        )


def run(args: argparse.Namespace) -> int:
    from s2st.streaming.audio_io import (
        MicrophoneSource,
        RecordingSink,
        SoundDeviceSink,
        WavFileSource,
        list_devices,
    )
    from s2st.streaming.engine import StreamingEngine

    if args.list_devices:
        inputs, outputs, din, dout = list_devices()
        print("inputs: ", *(f"  {i}{' *' if i == din else ''}: {n}" for i, n in inputs), sep="\n")
        print("outputs:", *(f"  {i}{' *' if i == dout else ''}: {n}" for i, n in outputs), sep="\n")
        return 0

    cfg = load_config(args.config)
    overrides = parse_overrides(args.set)
    if args.speculate:
        overrides.setdefault("turn.speculate", True)
    streaming = profile_config(args.profile, overrides)
    engine = StreamingEngine(
        vad=args.vad,
        turn_detector=None if args.no_smart_turn or not streaming.turn.speculate else "auto",
    )
    print(
        f"loading {cfg.asr.name} / {cfg.translator.name} / {cfg.tts.name} "
        f"({cfg.source_language} -> {cfg.target_language}) ...",
        flush=True,
    )
    loaded = engine.load(cfg, lambda msg, frac: print(f"  {msg}", flush=True))
    print(
        f"loaded in {loaded.load_s:.1f}s, warm-up {loaded.warmup_s:.1f}s, "
        f"capabilities {loaded.capabilities}"
    )

    realtime = not args.fast_replay
    if args.input:
        source = WavFileSource(
            args.input, streaming.capture_block_ms, realtime=realtime, speed=args.speed
        )
        sink = RecordingSink(24_000, streaming.playback.block_ms, realtime=realtime)
        measured_realtime = realtime and args.speed == 1.0
    else:
        source = MicrophoneSource(_device(args.input_device), streaming.capture_block_ms)
        sink = SoundDeviceSink(_device(args.output_device), streaming.playback.block_ms)
        measured_realtime = True
        print(
            "listening; Ctrl-C to stop (twice to abort). "
            "Use headphones: the microphone hears the speakers."
        )

    bus = EventBus()
    bus.subscribe(_Printer(args.quiet))
    events_file = open(args.events, "w", encoding="utf-8") if args.events else None  # noqa: SIM115
    if events_file:
        bus.subscribe(DecisionLog(maxlen=1, sink=events_file))
    session = engine.create_session(
        source, sink, streaming, bus, realtime=measured_realtime, debug=args.debug
    )

    interrupts = 0

    def on_sigint(signum, frame) -> None:
        nonlocal interrupts
        interrupts += 1
        if interrupts == 1:
            print("\nstopping: finishing what was said (Ctrl-C again to abort)", flush=True)
            session.stop()
        else:
            print("\naborting", flush=True)
            session.cancel()

    previous = signal.signal(signal.SIGINT, on_sigint)
    try:
        session.start()
        while not session.wait(timeout=0.2):
            pass
    finally:
        signal.signal(signal.SIGINT, previous)
        if events_file:
            events_file.close()

    summary = session.telemetry.summary()
    print_summary(summary)
    if args.summary:
        Path(args.summary).write_text(json.dumps(summary, indent=2, default=str))
    if args.output and isinstance(sink, RecordingSink):
        save_wav(args.output, Audio(sink.recording(), sink.sample_rate))
        print(f"wrote {args.output}")
    if session.error is not None:
        print(f"session failed in {session.failed_stage.value}: {session.error}", file=sys.stderr)
        return 1
    return 0
