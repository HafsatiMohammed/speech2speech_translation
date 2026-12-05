"""Streaming benchmark: commitment policies and profiles, latency *and* quality.

    # Deterministic, no models (CI-sized): tone speech, a reordering fake translator.
    .venv/bin/python -m benchmarks.streaming_bench fake

    # Real models, real speech, replayed at real-time pace (the simulator):
    export HF_HUB_CACHE=$PWD/.model-cache/huggingface
    .venvs/bench/bin/python -m benchmarks.streaming_bench \
        real --config configs/recommended/en-fr.yaml --language en --n 5

Every variant runs the full threaded pipeline on the same inputs, through the
real-time WAV simulator, so latency is what a live speaker would get. Quality
is measured against two baselines:

- the offline cascade on the same audio (CascadePipeline.run: whole utterance,
  same models): "how much does streaming cost?";
- the human reference from the manifest (real mode): "how good is it?".

A policy is never picked on latency alone: the table puts both side by side.
Results: results/streaming/<mode>-<name>.jsonl (one row per variant x input) and
a markdown summary next to it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "streaming"


@dataclass(frozen=True)
class Variant:
    name: str
    profile: str
    overrides: dict[str, Any] = field(default_factory=dict)
    note: str = ""


VARIANTS = [
    Variant("endpoint-only", "balanced", {"asr.policy": "endpoint", "mt.policy": "endpoint"},
            "commit only at pauses: the streaming quality ceiling"),
    Variant("LA-2 + boundary (balanced)", "balanced", {}, "default"),
    Variant("LA-2 + boundary (fast)", "fast", {}),
    Variant("LA-3 + boundary (quality)", "quality", {}),
    Variant("LA-2 + wait-3", "balanced", {"mt.policy": "wait_k", "mt.wait_k": 3}),
    Variant("hybrid LA-3 + boundary", "balanced", {"asr.agreement": 3, "asr.policy": "hybrid"}),
]  # fmt: skip


# --- metrics (dependency-free fallbacks; sacrebleu/jiwer-based ones in real mode) -----------


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    r = ref.split()
    return edit_distance(r, hyp.split()) / max(1, len(r))


def chrf_simple(ref: str, hyp: str, n: int = 6, beta: float = 2.0) -> float:
    """chrF2 (character n-grams 1..6, no spaces), sentence level, 0-100."""
    from collections import Counter

    r, h = ref.replace(" ", ""), hyp.replace(" ", "")
    precs, recs = [], []
    for k in range(1, n + 1):
        rc = Counter(r[i : i + k] for i in range(len(r) - k + 1))
        hc = Counter(h[i : i + k] for i in range(len(h) - k + 1))
        overlap = sum((rc & hc).values())
        if hc:
            precs.append(overlap / sum(hc.values()))
        if rc:
            recs.append(overlap / sum(rc.values()))
    if not precs or not recs:
        return 0.0
    p, rr = statistics.mean(precs), statistics.mean(recs)
    if p + rr == 0:
        return 0.0
    return 100 * (1 + beta**2) * p * rr / (beta**2 * p + rr)


# --- one run --------------------------------------------------------------------------------


def run_variant(
    engine, variant: Variant, audio: np.ndarray, sample_rate: int, speed: float = 1.0
) -> dict:
    from s2st.streaming.audio_io import RecordingSink, WavFileSource
    from s2st.streaming.config import profile_config
    from s2st.streaming.telemetry import EventBus

    cfg = profile_config(variant.profile, variant.overrides)
    bus = EventBus()
    src_words: list[str] = []
    tgt: list[str] = []
    partial_updates = {"asr": 0, "mt": 0}

    def on(e) -> None:
        if e.kind == "transcript_commit" and e.data.get("text"):
            src_words.append(e.data["text"])
        elif e.kind == "translation_commit" and e.data.get("text"):
            tgt.append(e.data["text"])
        elif e.kind == "partial_transcript":
            partial_updates["asr"] += 1
        elif e.kind == "partial_translation" and e.data.get("provisional"):
            partial_updates["mt"] += 1

    bus.subscribe(on)
    source = WavFileSource.from_array(audio, sample_rate, realtime=True, speed=speed)
    sink = RecordingSink(24_000, realtime=True)
    session = engine.create_session(source, sink, cfg, bus, realtime=speed == 1.0)
    started = time.perf_counter()
    if not session.run_until_done(timeout=600):
        session.cancel()
        session.wait(30)
        raise RuntimeError(f"{variant.name}: session did not finish")
    if session.error is not None:
        raise RuntimeError(f"{variant.name}: {session.error}")
    s = session.telemetry.summary()
    series = s["series"]

    def p(name: str, q: str = "p50"):
        return series.get(name, {}).get(q)

    lang = engine.loaded.config
    from s2st.streaming.text import join_units

    return {
        "variant": variant.name,
        "profile": variant.profile,
        "overrides": variant.overrides,
        "source": " ".join(src_words)
        if lang.source_language not in ("ja", "zh")
        else "".join(src_words),
        "target": join_units(tgt, lang.target_language),
        "first_playback_s": s["milestones_after_first_onset"]["first_playback_after_onset_s"],
        "first_translation_s": s["milestones_after_first_onset"]["first_translation_after_onset_s"],
        "first_word_lag_p50_s": p("first_word_to_playback_s"),
        "first_word_lag_p95_s": p("first_word_to_playback_s", "p95"),
        "lag_p50_s": p("source_to_playback_s"),
        "lag_p95_s": p("source_to_playback_s", "p95"),
        "lag_max_s": p("source_to_playback_s", "max"),
        "asr_commit_lag_p50_s": p("asr_commit_lag_s"),
        "mt_commit_wait_p50_s": p("mt_commit_wait_s"),
        "asr_runs": s["counters"].get("asr_runs", 0),
        "mt_commits": s["counters"].get("mt_commits", 0),
        "mt_provisional": partial_updates["mt"],
        "speedup_p50": p("tts_speedup"),
        "underruns": s["counters"].get("playback_underruns", 0),
        "rtf": s["rtf"],
        "wall_s": time.perf_counter() - started,
        "audio_s": len(audio) / sample_rate,
    }


def summarize(rows: list[dict], quality_keys: list[str]) -> str:
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return statistics.mean(xs) if xs else None

    def fmt(v, d=2):
        return "n/a" if v is None else f"{v:.{d}f}"

    head = [
        "variant",
        "first audio (s)",
        "lag first word p50 / p95 (s)",
        "lag last word p50 / p95 (s)",
        "ASR commit lag (s)",
        "MT commits",
        *quality_keys,
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, rs in by.items():
        cells = [
            name,
            fmt(mean(r["first_playback_s"] for r in rs)),
            f"{fmt(mean(r['first_word_lag_p50_s'] for r in rs))} / "
            f"{fmt(mean(r['first_word_lag_p95_s'] for r in rs))}",
            f"{fmt(mean(r['lag_p50_s'] for r in rs))} / {fmt(mean(r['lag_p95_s'] for r in rs))}",
            fmt(mean(r["asr_commit_lag_p50_s"] for r in rs)),
            fmt(mean(r["mt_commits"] for r in rs), 1),
            *(fmt(mean(r.get(k) for r in rs), 1) for k in quality_keys),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --- modes ----------------------------------------------------------------------------------


def fake_corpus() -> list[tuple[str, np.ndarray]]:
    """Three deterministic 'talks': pauses, one long sentence, and a run of short clauses."""
    from s2st.backends.fake import tone_speech

    return [
        ("pauses", tone_speech(list(range(16)) + [None] + list(range(16, 32))).samples),
        ("long", tone_speech([k for k in range(40) if k % 8 not in (3,)]).samples),  # few commas
        ("clauses", tone_speech(list(range(24)), gap_s=0.04).samples),
    ]


def mode_fake(args) -> list[dict]:
    from s2st.backends.fake import FakeReorderingTranslator, FakeToneASR
    from s2st.config import BackendConfig, PipelineConfig
    from s2st.streaming.engine import StreamingEngine

    engine = StreamingEngine(vad="energy")
    cfg = PipelineConfig(
        source_language="fr", target_language="en",
        asr=BackendConfig(name="fake_tones", params={"rtf": 0.1}),
        translator=BackendConfig(name="fake_reorder", params={"seconds_per_word": 0.01}),
        tts=BackendConfig(name="fake", params={"rtf": 0.05}),
    )  # fmt: skip
    engine.load(cfg)
    asr, mt = FakeToneASR(), FakeReorderingTranslator()
    rows = []
    for item, audio in fake_corpus():
        from s2st.types import Audio

        offline_src = asr.transcribe(Audio(audio, 16_000)).text
        offline_tgt = mt.translate(offline_src, "fr", "en").text
        for v in VARIANTS:
            row = run_variant(engine, v, audio, 16_000)
            row |= {
                "item": item,
                "src_wer_vs_offline": 100 * wer(offline_src, row["source"]),
                "chrf_vs_offline": chrf_simple(offline_tgt, row["target"]),
            }
            rows.append(row)
            print(
                f"{item:8} {v.name:30} lag p50 {row['lag_p50_s'] or 0:.2f}s  "
                f"chrF {row['chrf_vs_offline']:.1f}",
                flush=True,
            )
    return rows


def mode_real(args) -> list[dict]:
    from benchmarks.score import chrf, error_rate

    from s2st.audio import load_audio, resample
    from s2st.config import load_config
    from s2st.pipeline import CascadePipeline
    from s2st.streaming.engine import StreamingEngine

    cfg = load_config(args.config)
    items = []
    for line in (ROOT / "data/test_audio/manifest.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["language"] == args.language and cfg.target_language in e.get("references", {}):
            items.append(e)
    items = items[: args.n]
    if not items:
        sys.exit(f"no manifest items for {args.language} with a {cfg.target_language} reference")
    engine = StreamingEngine(vad="silero")
    loaded = engine.load(cfg)
    offline = CascadePipeline(
        loaded.asr, loaded.translator, loaded.tts, cfg.source_language, cfg.target_language
    )
    rows = []
    variants = [v for v in VARIANTS if not args.variants or v.name in args.variants]
    for e in items:
        audio = resample(load_audio(ROOT / e["path"]), 16_000)
        off = offline.run(audio)
        ref_src, ref_tgt = e["text"], e["references"][cfg.target_language]
        for v in variants:
            row = run_variant(engine, v, audio.samples, 16_000)
            row |= {
                "item": e["id"],
                "offline_source": off.transcript.text,
                "offline_target": off.translation.text,
                "reference_source": ref_src,
                "reference_target": ref_tgt,
            }
            rows.append(row)
            print(
                f"{e['id']:6} {v.name:30} lag p50 {row['lag_p50_s'] or 0:.2f}s  "
                f"{row['target'][:60]}",
                flush=True,
            )
    # Save the raw runs first: a scoring bug must not throw away half an hour of measurements.
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / f"real-{Path(args.config).stem}.raw.jsonl"
    raw.write_text("\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n")
    # Corpus-level quality per variant (the M1 scorers), copied onto each row of the variant.
    for v in variants:
        rs = [r for r in rows if r["variant"] == v.name]
        src_lang = cfg.source_language
        q = {
            "WER vs ref": error_rate(
                [r["reference_source"] for r in rs], [r["source"] for r in rs], src_lang
            )["value"],
            "chrF vs ref": chrf([r["reference_target"] for r in rs], [r["target"] for r in rs]),
            "chrF vs offline": chrf([r["offline_target"] for r in rs], [r["target"] for r in rs]),
        }
        for r in rs:
            r.update(q)
    off_rows = {r["item"]: r for r in rows}
    topline = {
        "WER vs ref": error_rate(
            [r["reference_source"] for r in off_rows.values()],
            [r["offline_source"] for r in off_rows.values()],
            cfg.source_language,
        )["value"],
        "chrF vs ref": chrf(
            [r["reference_target"] for r in off_rows.values()],
            [r["offline_target"] for r in off_rows.values()],
        ),
    }
    print(f"offline cascade topline: {topline}")
    for r in rows:
        r["offline_topline"] = topline
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("fake", help="deterministic tone-speech benchmark, no models")
    real = sub.add_parser("real", help="real models on data/test_audio")
    real.add_argument("--config", required=True)
    real.add_argument("--language", required=True, help="source language of the manifest items")
    real.add_argument("--n", type=int, default=5)
    real.add_argument("--variants", nargs="*", help="subset of variant names")
    parser.add_argument("--name", default=None, help="results file name (default: mode[-pair])")
    args = parser.parse_args(argv)

    rows = mode_fake(args) if args.mode == "fake" else mode_real(args)
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.name or (args.mode if args.mode == "fake" else f"real-{Path(args.config).stem}")
    (OUT / f"{name}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n"
    )
    keys = (
        ["src_wer_vs_offline", "chrf_vs_offline"]
        if args.mode == "fake"
        else ["WER vs ref", "chrF vs ref", "chrF vs offline"]
    )
    table = summarize(rows, keys)
    extra = ""
    if args.mode == "real":
        t = rows[0]["offline_topline"]
        extra = (
            "\n\nOffline cascade (same models, whole utterances): "
            f"WER vs ref {t['WER vs ref']:.1f}, chrF vs ref {t['chrF vs ref']:.1f}\n"
        )
    md = f"# Streaming benchmark: {name}\n\n{table}{extra}\n"
    (OUT / f"{name}.md").write_text(md)
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
