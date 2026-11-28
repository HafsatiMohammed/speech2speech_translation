"""Translation quality smoke test on FLORES+ devtest. Reported, never asserted.

    .venvs/nllb/bin/python src/mt_smoke_test.py nllb
    .venvs/marian/bin/python src/mt_smoke_test.py marian --directions en-ary
    .venvs/nllb/bin/python src/mt_smoke_test.py pivot --label pivot-nllb \
        --params '{"first": {"name": "nllb"}, "second": {"name": "nllb"}}' \
        --directions ary-ja,ja-ary

For each direction: the first N sentences of the devtest split
(openlanguagedata/flores_plus, gated: accept its terms on Hugging Face first),
corpus chrF (sacrebleu, default chrF2) and mean wall-clock latency per sentence.
One untimed warm-up call per direction comes first. Directions the backend
refuses (ValueError) are reported as unsupported and skipped. Rows are written
to results/mt-samples/<label>.tsv: direction, source, reference, output.

Needs the `mt-eval` extra (sacrebleu) in the backend's environment. Run it with
HF_HUB_CACHE pointing at .model-cache/huggingface, as src/test_asr_backends.sh does.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from huggingface_hub import hf_hub_download
from sacrebleu.metrics import CHRF

from s2st import registry

FLORES = {"en": "eng_Latn", "fr": "fra_Latn", "ja": "jpn_Jpan", "ary": "ary_Arab"}
DIRECTIONS = "en-fr,fr-en,en-ja,en-ary,ary-en,ary-fr,fr-ary"
ROOT = Path(__file__).resolve().parents[1]


def devtest(language: str, n: int) -> list[str]:
    path = hf_hub_download(
        "openlanguagedata/flores_plus", f"devtest/{FLORES[language]}.jsonl", repo_type="dataset"
    )
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    rows.sort(key=lambda r: int(r["id"]))
    return [r["text"] for r in rows[:n]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("backend")
    parser.add_argument("--params", default="{}", help="constructor params as JSON")
    parser.add_argument("--label", help="name of the TSV and of the report row")
    parser.add_argument("--directions", default=DIRECTIONS)
    parser.add_argument("-n", type=int, default=20)
    args = parser.parse_args()
    label = args.label or args.backend

    t0 = time.perf_counter()
    mt = registry.build("translator", args.backend, **json.loads(args.params))
    print(f"{label}: loaded in {time.perf_counter() - t0:.1f} s")

    out_dir = ROOT / "results" / "mt-samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / ".gitignore").exists():  # samples stay out of git, like tts-samples
        (out_dir / ".gitignore").write_text("*\n", encoding="utf-8")
    rows: list[tuple[str, str, str, str]] = []
    report: list[str] = []
    for direction in args.directions.split(","):
        src, tgt = direction.split("-")
        sources, refs = devtest(src, args.n), devtest(tgt, args.n)
        try:
            mt.translate(sources[0], src, tgt)  # warm-up, untimed
        except ValueError as exc:
            report.append(f"{label}\t{direction}\tunsupported\t-\t{exc}")
            continue
        hyps, seconds = [], []
        for text in sources:
            t = time.perf_counter()
            hyps.append(mt.translate(text, src, tgt).text)
            seconds.append(time.perf_counter() - t)
        chrf = CHRF().corpus_score(hyps, [refs]).score
        report.append(f"{label}\t{direction}\t{chrf:.1f}\t{statistics.mean(seconds):.2f}\t")
        rows += [(direction, s, r, h) for s, r, h in zip(sources, refs, hyps, strict=True)]
        print(report[-1], flush=True)

    with (out_dir / f"{label}.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["direction", "source", "reference", "output"])
        writer.writerows(rows)
    print("\nbackend\tdirection\tchrF\ts/sentence\tnote")
    print("\n".join(report))


if __name__ == "__main__":
    main()
