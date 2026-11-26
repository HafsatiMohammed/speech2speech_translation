"""Pipeline configuration. Config is data: validated once at the edge, then trusted."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class BackendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    # extra="forbid": a typo in a YAML key fails loudly instead of being ignored.
    model_config = ConfigDict(extra="forbid")

    source_language: str
    target_language: str
    asr: BackendConfig
    translator: BackendConfig
    tts: BackendConfig


def load_config(path, overrides=()):
    """Load a pipeline config, then apply dotted overrides such as 'asr.params.model=small'."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    for item in overrides:
        dotted, _, value = item.partition("=")
        *parents, leaf = dotted.split(".")
        node = data
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = yaml.safe_load(value)      # "false" -> False, "0.5" -> 0.5, text stays text
    return PipelineConfig.model_validate(data)  # a typo in a key still fails here
