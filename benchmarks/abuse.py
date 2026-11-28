"""M1 "break it": feed the offline pipeline inputs it was not built for.

    .venvs/bench/bin/python benchmarks/abuse.py [--config configs/recommended/en-fr.yaml]

Cases: 30 s of silence, 30 s of white noise, 30 s of synthetic music (chords and a
beat; no copyrighted recording), a 10-minute file (the test clips of the source
language looped), and speech in a language the config did not declare. Each case
runs the stages one by one, so a failure names its stage; the last column says
whether CascadePipeline.run itself would have told you. Results: one JSON line per
case in results/bench/abuse.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from s2st.audio import load_audio, resample  # noqa: E402
from s2st.config import load_config  # noqa: E402
from s2st.pipeline import CascadePipeline  # noqa: E402
from s2st.types import Audio  # noqa: E402

SR = 16_000
CLIPS = ROOT / "data" / "test_audio"


def silence(seconds: float) -> Audio:
    return Audio(np.zeros(int(seconds * SR), dtype=np.float32), SR)


def noise(seconds: float) -> Audio:
    rng = np.random.default_rng(0)
    return Audio((0.1 * rng.standard_normal(int(seconds * SR))).astype(np.float32), SR)


def music(seconds: float) -> Audio:
    """Four-chord loop with harmonics plus a kick on every beat (120 bpm)."""
    t = np.arange(int(seconds * SR)) / SR
    chords = [
        (220.0, 277.2, 329.6),
        (196.0, 246.9, 293.7),
        (174.6, 220.0, 261.6),
        (196.0, 246.9, 311.1),
    ]
    out = np.zeros_like(t)
    for i, chord in enumerate(chords):
        mask = (t // 2 % len(chords)) == i
        for f in chord:
            for h, a in ((1, 1.0), (2, 0.4), (3, 0.2)):
                out += mask * a * np.sin(2 * np.pi * f * h * t)
    beat = t % 0.5
    out += 3 * np.exp(-beat * 30) * np.sin(2 * np.pi * 60 * beat)
    return Audio((0.3 * out / np.abs(out).max()).astype(np.float32), SR)


def clips(lang: str) -> list[Audio]:
    return [resample(load_audio(p), SR) for p in sorted((CLIPS / lang).glob("*.wav"))]


def looped(lang: str, seconds: float) -> Audio:
    gap = np.zeros(SR // 2, dtype=np.float32)
    parts, total = [], 0
    while total < seconds * SR:
        for a in clips(lang):
            parts += [a.samples, gap]
            total += len(a.samples) + len(gap)
    return Audio(np.concatenate(parts)[: int(seconds * SR)], SR)


def run_case(pipe: CascadePipeline, name: str, audio: Audio) -> dict:
    row: dict = {"case": name, "input_s": round(audio.duration_s, 1), "stages": {}}
    stage = "asr"
    try:
        t = time.perf_counter()
        tr = pipe.asr.transcribe(
            resample(audio, pipe.asr.sample_rate), language=pipe.source_language
        )
        row["stages"]["asr"] = round(time.perf_counter() - t, 2)
        row["transcript"] = tr.text[:300] + ("..." if len(tr.text) > 300 else "")
        row["transcript_chars"], row["transcript_language"] = len(tr.text), tr.language
        stage = "translate"
        t = time.perf_counter()
        mt = pipe.translator.translate(tr.text, tr.language, pipe.target_language)
        row["stages"]["translate"] = round(time.perf_counter() - t, 2)
        row["translation"] = mt.text[:300] + ("..." if len(mt.text) > 300 else "")
        row["translation_chars"] = len(mt.text)
        stage = "tts"
        t = time.perf_counter()
        out = pipe.tts.synthesize(mt.text, pipe.target_language)
        row["stages"]["tts"] = round(time.perf_counter() - t, 2)
        row["output_s"] = round(out.duration_s, 1)
        row["result"] = "ok"
    except Exception as exc:  # noqa: BLE001
        row["result"] = f"FAILED in {stage}: {type(exc).__name__}: {str(exc)[:300]}"
        row["traceback_tail"] = traceback.format_exc().splitlines()[-4:]
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/recommended/en-fr.yaml")
    ap.add_argument("--other-language", default="ja", help="speech the config does not declare")
    ap.add_argument("--long-s", type=float, default=600)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config)
    pipe = CascadePipeline.from_config(cfg)
    pipe.asr.transcribe(clips(cfg.source_language)[0], language=cfg.source_language)  # warm up
    cases = {
        "silence-30s": lambda: silence(30),
        "noise-30s": lambda: noise(30),
        "music-30s": lambda: music(30),
        f"long-{args.long_s:.0f}s": lambda: looped(cfg.source_language, args.long_s),
        f"undeclared-{args.other_language}": lambda: clips(args.other_language)[0],
    }
    out = ROOT / "results" / "bench" / "abuse.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, make in cases.items():
        if args.only and name not in args.only:
            continue
        row = {"config": args.config, **run_case(pipe, name, make())}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
