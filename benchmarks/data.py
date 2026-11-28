"""Prepare the benchmark data under data/bench/. Idempotent; downloads go to .model-cache/.

    .venvs/bench/bin/python benchmarks/data.py

Writes:
  text.jsonl     FLORES+ devtest, first 50 sentences, 9 languages (one row per sentence id,
                 with the text in every language)
  speech.jsonl   FLEURS dev, 20 utterances per FLEURS language, only sentences present in all
                 8 FLEURS languages; plus 20 MoulSot-Full test clips (Darija, no translation)
  fleurs_flores_map.json  how FLEURS sentence ids map to FLORES+ (checked on the English text)
  audio/<lang>/<id>.wav

FLEURS rows carry references in the 8 FLEURS languages (their own transcripts). The Darija
reference for a FLEURS sentence is the FLORES+ ary_Arab text of the same FLORES sentence,
used only if the English FLEURS text matches the English FLORES+ text.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import unicodedata
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.common import DATA, LANGS, N_SPEECH, N_TEXT  # noqa: E402

FLORES = "openlanguagedata/flores_plus"
FLEURS_SPLIT = "dev"


def _get_test_audio():
    """scripts/get_test_audio.py, reused for the FLEURS and MoulSot download code."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "get_test_audio.py"
    spec = importlib.util.spec_from_file_location("get_test_audio", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flores(split: str, code: str) -> dict[int, str]:
    path = hf_hub_download(FLORES, f"{split}/{code}.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return {int(r["id"]): r["text"] for r in rows}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_text() -> None:
    tables = {code: flores("devtest", fl) for code, (fl, _, _) in LANGS.items()}
    ids = sorted(tables["en"])[:N_TEXT]
    rows = [{"id": i, "text": {code: tables[code][i] for code in LANGS}} for i in ids]
    write_jsonl(DATA / "text.jsonl", rows)
    print(f"text: {len(rows)} FLORES+ devtest sentences x {len(LANGS)} languages")


def prepare_speech() -> None:
    gta = _get_test_audio()
    fleurs_langs = {code: f for code, (_, f, _) in LANGS.items() if f}
    tables = {
        code: gta.read_fleurs_tsv(gta.fetch(gta.FLEURS_REPO, f"data/{f}/{FLEURS_SPLIT}.tsv"))
        for code, f in fleurs_langs.items()
    }
    shared = sorted(set.intersection(*(set(t) for t in tables.values())), key=int)

    # FLEURS id -> FLORES+ sentence, by the English text, over both FLORES+ splits.
    eng = {("dev", i): t for i, t in flores("dev", "eng_Latn").items()}
    eng |= {("devtest", i): t for i, t in flores("devtest", "eng_Latn").items()}
    by_text = {norm(t): key for key, t in eng.items()}
    mapping = {sid: by_text.get(norm(tables["en"][sid][1])) for sid in shared}
    mapped = {sid: key for sid, key in mapping.items() if key}
    same_id = sum(1 for sid, key in mapped.items() if int(sid) == key[1])
    report = {
        "fleurs_split": FLEURS_SPLIT,
        "shared_sentences": len(shared),
        "mapped_by_english_text": len(mapped),
        "mapped_with_same_numeric_id": same_id,
        "flores_splits": sorted({key[0] for key in mapped.values()}),
        "unmapped_ids": [sid for sid in shared if sid not in mapped][:50],
    }
    chosen = [sid for sid in shared if sid in mapped][:N_SPEECH]
    ary = {split: flores(split, "ary_Arab") for split in ("dev", "devtest")}

    out = DATA / "audio"
    records = []
    for code, f in fleurs_langs.items():
        wanted = {tables[code][sid][0]: out / code / f"{sid}.wav" for sid in chosen}
        missing = {n: p for n, p in wanted.items() if not p.exists()}
        if missing:
            print(f"FLEURS {f}: extracting {len(missing)} clips", flush=True)
            gta.extract_wavs(
                gta.fetch(gta.FLEURS_REPO, f"data/{f}/audio/{FLEURS_SPLIT}.tar.gz"), missing
            )
        for sid in chosen:
            split, fid = mapped[sid]
            refs = {other: tables[other][sid][1] for other in fleurs_langs}
            refs["ary"] = ary[split][fid]
            records.append({
                "source": "fleurs", "id": sid, "language": code,
                "path": str((out / code / f"{sid}.wav").relative_to(DATA.parents[1])),
                "text": tables[code][sid][1], "references": refs,
                "flores": {"split": split, "id": fid},
            })  # fmt: skip

    existing = sorted((out / "ary").glob("*.wav")) if (out / "ary").exists() else []
    if len(existing) < N_SPEECH:
        print("MoulSot: streaming the test split", flush=True)
        darija = gta.get_moulsot(N_SPEECH, out)
        write_jsonl(DATA / "moulsot.jsonl", darija)
    for row in [r for r in _read(DATA / "moulsot.jsonl")][:N_SPEECH]:
        row["path"] = str(Path(row["path"]).resolve().relative_to(DATA.parents[1]))
        records.append(row)

    write_jsonl(DATA / "speech.jsonl", records)
    (DATA / "fleurs_flores_map.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"speech: {len(records)} utterances; FLEURS->FLORES map: {json.dumps(report)[:300]}")


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


if __name__ == "__main__":
    prepare_text()
    prepare_speech()
