"""Constants and small helpers shared by the benchmark scripts. Uses s2st as a library only."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bench"
RESULTS = Path(os.environ.get("S2ST_BENCH_RESULTS", ROOT / "results" / "bench"))
"""Raw results. The pilot writes to results/bench/pilot/ through S2ST_BENCH_RESULTS."""
CACHE = ROOT / ".model-cache" / "huggingface"
ENVS = {name: ROOT / ".venvs" / name for name in ("bench", "bench-habibi", "bench-comet")}

# Pipeline code -> (FLORES+ code, FLEURS id or None, English name)
LANGS: dict[str, tuple[str, str | None, str]] = {
    "en": ("eng_Latn", "en_us", "English"),
    "fr": ("fra_Latn", "fr_fr", "French"),
    "ary": ("ary_Arab", None, "Darija"),
    "pt": ("por_Latn", "pt_br", "Portuguese"),
    "ja": ("jpn_Jpan", "ja_jp", "Japanese"),
    "zh": ("cmn_Hans", "cmn_hans_cn", "Mandarin"),
    "it": ("ita_Latn", "it_it", "Italian"),
    "es": ("spa_Latn", "es_419", "Spanish"),
    "ru": ("rus_Cyrl", "ru_ru", "Russian"),
}
CODES = list(LANGS)
DIRECTIONS = [(s, t) for s in CODES for t in CODES if s != t]
CER_LANGS = {"ja", "zh", "ary"}
"""Scored with CER; every other language with WER."""

N_TEXT = 50  # FLORES+ devtest sentences for MT
N_TTS = 20  # FLORES+ devtest sentences for TTS
N_SPEECH = 20  # FLEURS / MoulSot utterances per language


def hf_env() -> dict[str, str]:
    """Environment for a child process: weights in the repo cache, offline once cached."""
    env = dict(os.environ)
    env["HF_HUB_CACHE"] = str(CACHE)
    env["HUGGINGFACE_HUB_CACHE"] = str(CACHE)
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = str(ROOT)
    return env


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut by a crash: ignored, the item is measured again
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append one record and flush it to disk, so a crash loses at most the current item."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    yield from read_jsonl(path)
