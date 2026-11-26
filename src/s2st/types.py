"""Values that cross stage boundaries.

Everything here is immutable on purpose: once M2 puts stages in separate tasks
(and M4 in separate processes), a value that can be mutated after it was handed
to a queue is a bug you will spend an evening on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Audio:
    """Mono float32 PCM in [-1, 1]. The only audio representation inside the system."""

    samples: np.ndarray
    sample_rate: int

    def __post_init__(self) -> None:
        if self.samples.ndim != 1:
            raise ValueError(f"Audio must be mono (1-D), got shape {self.samples.shape}")
        if self.samples.dtype != np.float32:
            raise ValueError(f"Audio must be float32, got {self.samples.dtype}")
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    language: str


@dataclass(frozen=True, slots=True)
class Translation:
    text: str
    source_language: str
    target_language: str


@dataclass(frozen=True, slots=True)
class TimedWord:
    """One recognized word and where it is in time (seconds; the clock depends on the caller)."""

    text: str
    start_s: float
    end_s: float
