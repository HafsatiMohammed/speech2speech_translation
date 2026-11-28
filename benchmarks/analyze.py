"""Summary tables computed from the raw results files only (results/bench/*.jsonl).

Used by bench.py (judge choice, pivot hops, Phase 2 selection) and by report.py, so the
selection and the report always agree with the raw data. Needs sacrebleu and jiwer.

Definitions:
  latency       per-item wall time of the stage (s2st.timing spans); p50 / p95 over items
  RTF           sum of stage time / sum of audio seconds (ASR: input audio, TTS: output audio)
  throughput    ASR/TTS: audio seconds per wall second (= 1 / RTF);
                MT: sentences per second and output tokens per second (backend tokenizer)
  peak memory   footprint_peak: the kernel's lifetime max phys_footprint of the worker
                process (load + warm-up + items), which includes Metal/unified GPU memory;
                RSS/USS peaks and GPU allocator peaks are sampled every 0.1 s
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any

from benchmarks.common import RESULTS, read_jsonl
from benchmarks.score import chrf, error_rate

TIE_QUALITY = 1.0  # chrF points or WER/CER points: a near tie, the faster one wins
GB = 1024**3


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def runs(stage: str) -> dict[str, dict]:
    """Last finished run record per key (ok, error or aborted-memory)."""
    out: dict[str, dict] = {}
    for r in read_jsonl(RESULTS / f"{stage}-runs.jsonl"):
        if r.get("key"):
            if r["status"] == "ok" or out.get(r["key"], {}).get("status") != "ok":
                out[r["key"]] = r
    return out


def rows(stage: str) -> dict[str, list[dict]]:
    """Result rows per key, one per item (the last one if an item was measured twice)."""
    by: dict[str, dict[Any, dict]] = defaultdict(dict)
    for r in read_jsonl(RESULTS / f"{stage}.jsonl"):
        by[r["key"]][r["item"]] = r
    return {k: list(v.values()) for k, v in by.items()}


def memory(run: dict | None) -> dict[str, float | None]:
    """Peak memory of one worker run, in GB."""
    if not run or "mem_run" not in run:
        return {"footprint": None, "rss": None, "uss": None, "gpu": None, "loaded": None}
    peak = {**run.get("mem_load_peak", {})}
    for k, v in run["mem_run"]["peak"].items():
        peak[k] = max(peak.get(k, 0), v)
    gpu = max(peak.get("mps_driver", 0), peak.get("mlx_peak", 0))
    loaded = run.get("mem_loaded", {}).get("footprint")
    return {
        "footprint": peak.get("footprint_peak", 0) / GB,
        "rss": peak.get("rss", 0) / GB,
        "uss": peak.get("uss", 0) / GB,
        "gpu": gpu / GB if gpu else None,
        "loaded": loaded / GB if loaded else None,
    }


def _base(key: str, run: dict | None, items: list[dict], stage_spans: tuple[str, ...]) -> dict:
    times = [sum(r["times"].get(s, 0.0) for s in stage_spans) for r in items]
    return {
        "key": key,
        "n": len(items),
        "status": run["status"] if run else "missing",
        "load_s": run.get("load_s") if run else None,
        "p50": pct(times, 0.5),
        "p95": pct(times, 0.95),
        "mean": statistics.mean(times) if times else None,
        "total_s": sum(times),
        "mem": memory(run),
    }


def asr_summary() -> list[dict]:
    rs, out = runs("asr"), []
    for key, items in rows("asr").items():
        b = _base(key, rs.get(key), items, ("asr",))
        audio = sum(r["audio_s"] for r in items)
        lang = items[0]["lang"]
        err = error_rate([r["ref"] for r in items], [r["hyp"] for r in items], lang)
        b |= {"backend": items[0]["backend"], "lang": lang, "metric": err["metric"],
              "err": err["value"], "audio_s": audio, "rtf": b["total_s"] / audio,
              "throughput": audio / b["total_s"] if b["total_s"] else None}  # fmt: skip
        out.append(b)
    return out


def comet_scores() -> dict[tuple[str, Any], float]:
    return {(r["key"], r["item"]): r["comet"] for r in read_jsonl(RESULTS / "comet.jsonl")}


def mt_summary() -> list[dict]:
    rs, comet, out = runs("mt"), comet_scores(), []
    for key, items in rows("mt").items():
        b = _base(key, rs.get(key), items, ("translate",))
        cs = [comet[(key, r["item"])] for r in items if (key, r["item"]) in comet]
        toks = [r["out_tokens"] for r in items if r.get("out_tokens") is not None]
        b |= {"backend": items[0]["backend"], "src": items[0]["src"], "tgt": items[0]["tgt"],
              "chrf": chrf([r["ref"] for r in items], [r["hyp"] for r in items]),
              "comet": statistics.mean(cs) if len(cs) == len(items) else None,
              "sent_per_s": len(items) / b["total_s"] if b["total_s"] else None,
              "tok_per_s": sum(toks) / b["total_s"] if toks and b["total_s"] else None,
              "empty": sum(1 for r in items if not r["hyp"].strip())}  # fmt: skip
        out.append(b)
    return out


def tts_summary() -> list[dict]:
    rs, judged, out = runs("tts"), rows("judge"), []
    for key, items in rows("tts").items():
        b = _base(key, rs.get(key), items, ("tts",))
        backend, lang = items[0]["backend"], items[0]["lang"]
        audio = sum(r["audio_s"] for r in items)
        jkey = next((k for k in judged if k.endswith(f"|tts:{backend}|{lang}")), None)
        err = {"metric": None, "value": None}
        if jkey:
            j = judged[jkey]
            err = error_rate([r["ref"] for r in j], [r["hyp"] for r in j], lang)
        b |= {"backend": backend, "lang": lang, "metric": err["metric"], "err": err["value"],
              "judge": jkey.split("|")[1] if jkey else None, "audio_s": audio,
              "rtf": b["total_s"] / audio if audio else None,
              "throughput": audio / b["total_s"] if b["total_s"] else None,
              # Every TTS adapter returns the whole utterance at once (no streaming), so the
              # time to full output is the synthesis latency itself.
              "ttfo_p50": b["p50"]}  # fmt: skip
        out.append(b)
    return out


def pick(cands: list[dict], quality: str, higher_better: bool, speed: str = "mean") -> dict | None:
    """Best quality; among candidates within TIE_QUALITY of it, the fastest."""
    cands = [c for c in cands if c.get(quality) is not None and c["status"] == "ok"]
    if not cands:
        return None
    best = (max if higher_better else min)(c[quality] for c in cands)
    near = [c for c in cands if abs(c[quality] - best) <= TIE_QUALITY]
    return min(near, key=lambda c: c[speed] if c[speed] is not None else float("inf"))


def best_asr(lang: str, table: list[dict] | None = None) -> dict | None:
    return pick([r for r in (table or asr_summary()) if r["lang"] == lang], "err", False)


def best_mt(
    src: str, tgt: str, table: list[dict] | None = None, direct_only: bool = False
) -> dict | None:
    cands = [r for r in (table or mt_summary()) if r["src"] == src and r["tgt"] == tgt]
    if direct_only:
        cands = [r for r in cands if not r["backend"].startswith("pivot:")]
    return pick(cands, "chrf", True)
