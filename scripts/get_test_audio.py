"""Download a few test recordings for end-to-end runs.

    python scripts/get_test_audio.py                       # 5 per language, defaults below
    python scripts/get_test_audio.py --n 10 --langs fr_fr de_de --darija 0

FLEURS (google/fleurs): the same FLORES sentences read aloud in each language, so a
sentence id gives you the recording in one language and the reference text in all the
others. Only sentences present in every requested language are kept.

MoulSot (atlasia/MoulSot-Full, test split): real Darija recordings with transcripts.
No reference translation exists for these.

Writes data/test_audio/<lang>/<id>.wav (16 kHz mono) and data/test_audio/manifest.jsonl.
Downloads go to the Hugging Face cache (HF_HUB_CACHE if set). FLEURS ships each split as
one archive, about 100 to 200 MB per language for the dev split used here.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import tarfile
from pathlib import Path

import soundfile as sf

FLEURS_REPO = "google/fleurs"
MOULSOT_REPO = "atlasia/MoulSot-Full"
SPECIAL_CODES = {"cmn": "zh"}


def pipeline_code(fleurs_lang: str) -> str:
    """fr_fr -> fr, es_419 -> es, cmn_hans_cn -> zh."""
    prefix = fleurs_lang.split("_")[0]
    return SPECIAL_CODES.get(prefix, prefix)


def fetch(repo: str, filename: str) -> str:
    """Download one file of a dataset repo and return its local path. Replaced in tests."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type="dataset")


def read_fleurs_tsv(path: str) -> dict[str, tuple[str, str]]:
    """Return {sentence id: (wav file name, original text)}, first recording per sentence."""
    rows: dict[str, tuple[str, str]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) >= 3:
                rows.setdefault(row[0], (row[1], row[2]))
    return rows


def extract_wavs(tar_path: str, wanted: dict[str, Path]) -> set[str]:
    """Write each wanted file (basename -> output path) out of a .tar.gz. Return those found."""
    found: set[str] = set()
    with tarfile.open(tar_path, "r:gz") as archive:
        for member in archive:
            name = os.path.basename(member.name)
            if member.isfile() and name in wanted:
                data = archive.extractfile(member).read()
                samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
                wanted[name].parent.mkdir(parents=True, exist_ok=True)
                sf.write(wanted[name], samples.mean(axis=1), rate, subtype="PCM_16")
                found.add(name)
                if len(found) == len(wanted):
                    break
    return found


def get_fleurs(langs: list[str], n: int, split: str, out: Path) -> list[dict]:
    tables = {}
    for lang in langs:
        print(f"FLEURS {lang}: transcripts", flush=True)
        tables[lang] = read_fleurs_tsv(fetch(FLEURS_REPO, f"data/{lang}/{split}.tsv"))
    shared = sorted(set.intersection(*(set(t) for t in tables.values())), key=int)[:n]
    if len(shared) < n:
        print(f"only {len(shared)} sentences are shared by all of {langs}", file=sys.stderr)

    records = []
    for lang in langs:
        code = pipeline_code(lang)
        wanted = {tables[lang][sid][0]: out / code / f"{sid}.wav" for sid in shared}
        print(f"FLEURS {lang}: audio archive (large, cached after the first time)", flush=True)
        found = extract_wavs(fetch(FLEURS_REPO, f"data/{lang}/audio/{split}.tar.gz"), wanted)
        for sid in shared:
            wav_name, text = tables[lang][sid]
            if wav_name not in found:
                print(f"missing {wav_name} in the {lang} archive", file=sys.stderr)
                continue
            references = {pipeline_code(other): tables[other][sid][1] for other in langs}
            records.append(
                {
                    "source": "fleurs",
                    "id": sid,
                    "language": code,
                    "path": str(out / code / f"{sid}.wav"),
                    "text": text,
                    "references": references,
                }
            )
    return records


def get_moulsot(n: int, out: Path, min_seconds: float = 3.0) -> list[dict]:
    try:
        from datasets import Audio, load_dataset
    except ModuleNotFoundError:
        print("Darija skipped: pip install datasets", file=sys.stderr)
        return []
    print("MoulSot: streaming the test split", flush=True)
    rows = load_dataset(MOULSOT_REPO, split="test", streaming=True)
    rows = rows.cast_column("audio", Audio(decode=False))
    records = []
    for row in rows:
        if len(records) == n:
            break
        if not row.get("text") or (row.get("duration") or 0) < min_seconds:
            continue
        audio = row["audio"]
        data = audio.get("bytes")
        if data is None:
            data = Path(audio["path"]).read_bytes()
        samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        path = out / "ary" / f"{row['id']}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, samples.mean(axis=1), rate, subtype="PCM_16")
        records.append(
            {
                "source": "moulsot",
                "id": row["id"],
                "language": "ary",
                "path": str(path),
                "text": row["text"],
                "references": {"ary": row["text"]},
            }
        )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--langs", nargs="*", default=["en_us", "fr_fr", "de_de", "ja_jp"])
    parser.add_argument("--n", type=int, default=5, help="sentences per language")
    parser.add_argument("--darija", type=int, default=5, help="MoulSot clips (0 to skip)")
    parser.add_argument("--split", default="dev", help="FLEURS split: dev is the smallest")
    parser.add_argument("--out", type=Path, default=Path("data/test_audio"))
    args = parser.parse_args(argv)

    records = get_fleurs(args.langs, args.n, args.split, args.out) if args.langs else []
    if args.darija:
        records += get_moulsot(args.darija, args.out)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\n{len(records)} recordings in {args.out}/, listed in {args.out}/manifest.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
