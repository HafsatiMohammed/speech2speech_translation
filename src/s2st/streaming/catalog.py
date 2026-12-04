"""Which language pairs can be offered, and with which pipeline config.

A pair is offered only if a pipeline config exists for it. configs/recommended/
holds one per direction, each chosen by the M1 benchmark from backends verified
on real weights, so every pair in the GUI is one that was measured. Nothing is
inferred from model cards here, and no combination is assembled on the fly.

"Simulation" offers every pair among the same languages with the fake
backends: no downloads, instant load, for trying the app and for tests.
Automatic source-language detection is not offered: none of the recommended
ASR configs reports a reliable language (Parakeet reports none), and the
translators need the source language.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from s2st.config import BackendConfig, PipelineConfig, load_config

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIR = ROOT / "configs" / "recommended"

LANGUAGE_NAMES = {
    "en": "English", "fr": "French", "es": "Spanish", "it": "Italian", "pt": "Portuguese",
    "de": "German", "ru": "Russian", "ja": "Japanese", "zh": "Chinese",
    "ary": "Darija (Moroccan Arabic)",
    "ar": "Arabic", "nl": "Dutch", "pl": "Polish", "ko": "Korean", "tr": "Turkish",
}  # fmt: skip


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code, code)


@dataclass(frozen=True)
class PairEntry:
    source: str
    target: str
    path: Path | None  # None for simulation
    summary: str  # "mlx_stt / prompted_lm / kittentts"

    def config(self) -> PipelineConfig:
        if self.path is None:
            return simulation_config(self.source, self.target)
        return load_config(self.path)


def simulation_config(source: str, target: str) -> PipelineConfig:
    return PipelineConfig(
        source_language=source,
        target_language=target,
        asr=BackendConfig(name="fake", params={"words_per_second": 2.5, "rtf": 0.05}),
        translator=BackendConfig(name="fake", params={"seconds_per_word": 0.01}),
        tts=BackendConfig(name="fake", params={"sample_rate": 24000, "rtf": 0.05}),
    )


class Catalog:
    def __init__(self, entries: list[PairEntry]) -> None:
        self.entries = {(e.source, e.target): e for e in entries}

    @classmethod
    def from_directory(cls, directory: str | Path | None = None) -> Catalog:
        entries = []
        for path in sorted(Path(directory or DEFAULT_DIR).glob("*.yaml")):
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
                cfg = PipelineConfig.model_validate(data)
            except Exception:  # not a pipeline config: skip it, do not offer it
                continue
            summary = f"{cfg.asr.name} / {cfg.translator.name} / {cfg.tts.name}"
            entries.append(PairEntry(cfg.source_language, cfg.target_language, path, summary))
        return cls(entries)

    @classmethod
    def simulation(cls, languages: list[str]) -> Catalog:
        return cls([
            PairEntry(s, t, None, "fake / fake / fake")
            for s in languages for t in languages if s != t
        ])  # fmt: skip

    def sources(self) -> list[str]:
        return sorted({s for s, _ in self.entries}, key=language_name)

    def targets(self, source: str) -> list[str]:
        return sorted({t for s, t in self.entries if s == source}, key=language_name)

    def get(self, source: str, target: str) -> PairEntry | None:
        return self.entries.get((source, target))

    def __len__(self) -> int:
        return len(self.entries)
