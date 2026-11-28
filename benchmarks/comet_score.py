"""COMET (Unbabel/wmt22-comet-da) for every MT output in results/bench/mt.jsonl.

    .venvs/bench-comet/bin/python benchmarks/comet_score.py

Runs alone, after generation, in its own environment (unbabel-comet pins transformers<5).
Appends one row per (key, item) to results/bench/comet.jsonl and skips rows already
scored, like the other stages. Memory is sampled with the same guard as the workers.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import RESULTS, append_jsonl, read_jsonl  # noqa: E402
from benchmarks.measure import MemorySampler, package_versions, system_info  # noqa: E402

MODEL = "Unbabel/wmt22-comet-da"
BATCH = 16
ACCEL = "cpu"  # pilot: mps and cpu took the same time (9 s for 21 segments incl. 7 s load)


def main() -> int:
    from comet import download_model, load_from_checkpoint

    out = RESULTS / "comet.jsonl"
    done = {(r["key"], r["item"]) for r in read_jsonl(out)}
    todo = [r for r in read_jsonl(RESULTS / "mt.jsonl") if (r["key"], r["item"]) not in done]
    sampler = MemorySampler().start()
    t0 = time.time()
    model = load_from_checkpoint(download_model(MODEL))
    load_s = time.time() - t0
    print(f"COMET: {len(todo)} segments to score (loaded in {load_s:.0f} s)", flush=True)
    for i in range(0, len(todo), 256):
        chunk = todo[i : i + 256]
        data = [{"src": r["src_text"], "mt": r["hyp"] or "", "ref": r["ref"]} for r in chunk]
        scores = model.predict(
            data, batch_size=BATCH, gpus=0, num_workers=1, progress_bar=False, accelerator=ACCEL
        ).scores  # num_workers=0 fails on macOS in comet 2.2.7 (multiprocessing_context)
        for r, score in zip(chunk, scores, strict=True):
            append_jsonl(out, {"key": r["key"], "item": r["item"], "comet": float(score)})
        print(f"  {i + len(chunk)}/{len(todo)}", flush=True)
    append_jsonl(RESULTS / "comet-runs.jsonl", {
        "model": MODEL, "load_s": load_s, "n": len(todo), "seconds": time.time() - t0,
        "mem_run": sampler.stop(), "system": system_info(), "packages": package_versions(),
    })  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
