"""Model lifetime > session lifetime: load and warm up once, run many sessions.

ADR 0002 left one question open for M2: who pays the first-call cost? Here,
the engine does, before the first session: `load()` builds the backends
through the registry (exactly as the offline pipeline does), then calls each
one once with throwaway input so lazy initialization, kernel compilation and
allocator growth happen outside any measured session. Sessions reuse the
loaded objects; restarting a session costs threads and queues, not models.

Backends are cached by (kind, name, params). Switching language pair loads
only what differs, and releases what the new pair no longer uses.
"""

from __future__ import annotations

import gc
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from s2st import registry
from s2st.config import BackendConfig, PipelineConfig
from s2st.ports import ASR, TTS, ContextualTranslator, Translator, WordTimestampASR
from s2st.streaming.audio_io import AudioSink, AudioSource
from s2st.streaming.config import StreamingConfig
from s2st.streaming.runtime import lock_for
from s2st.streaming.session import StreamingSession
from s2st.streaming.telemetry import EventBus
from s2st.streaming.turn import SmartTurnDetector, TurnDetector
from s2st.streaming.vad import EnergyVAD, SileroVAD, VoiceActivityDetector
from s2st.types import Audio

logger = logging.getLogger("s2st.streaming.engine")

Progress = Callable[[str, float], None]


def _key(kind: str, backend: BackendConfig) -> str:
    return f"{kind}:{backend.name}:{json.dumps(backend.params, sort_keys=True, default=str)}"


@dataclass(frozen=True)
class LoadedPipeline:
    config: PipelineConfig
    asr: ASR
    translator: Translator
    tts: TTS
    load_s: float
    warmup_s: float

    @property
    def capabilities(self) -> dict[str, bool]:
        return {
            "word_timestamps": isinstance(self.asr, WordTimestampASR),
            "contextual_translation": isinstance(self.translator, ContextualTranslator),
        }


class StreamingEngine:
    def __init__(
        self,
        vad: str = "silero",
        vad_params: dict[str, Any] | None = None,
        turn_detector: str | TurnDetector | None = "auto",
    ) -> None:
        """vad: "silero" (default) or "energy" (deterministic, for tests and fake pipelines).

        turn_detector: "smart_turn", None, a TurnDetector instance, or "auto" (Smart Turn
        with the Silero VAD, none with the energy VAD). Loaded by `load()` with the models
        (8 MB, about 10 ms per call); a session uses it only when turn.speculate is on. If it
        cannot be loaded, speculative turns still work, confirmed by silence alone.
        """
        self._vad_kind = vad
        self._vad_params = dict(vad_params or {})
        self._vad: VoiceActivityDetector | None = None
        if turn_detector == "auto":
            turn_detector = "smart_turn" if vad == "silero" else None
        self._turn_kind = turn_detector
        self._turn: TurnDetector | None = (
            None if turn_detector is None or isinstance(turn_detector, str) else turn_detector
        )
        self._cache: dict[str, Any] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._loaded: LoadedPipeline | None = None
        self._session: StreamingSession | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> LoadedPipeline | None:
        return self._loaded

    def vad(self) -> VoiceActivityDetector:
        if self._vad is None:
            self._vad = (
                SileroVAD(**self._vad_params)
                if self._vad_kind == "silero"
                else EnergyVAD(**self._vad_params)
            )
        return self._vad

    def turn_detector(self) -> TurnDetector | None:
        """The turn-end detector, loaded on first call (downloaded once into the HF cache)."""
        if self._turn is None and self._turn_kind == "smart_turn":
            started = time.perf_counter()
            detector = SmartTurnDetector()
            detector(np.zeros(16_000, dtype=np.float32))  # warm-up
            self._turn = detector
            logger.info("Smart Turn loaded in %.2f s", time.perf_counter() - started)
        return self._turn

    def load(
        self, cfg: PipelineConfig, progress: Progress = lambda msg, frac: None
    ) -> LoadedPipeline:
        """Build (or reuse) the three backends and the VAD, then warm them up. Blocking."""
        with self._lock:
            if self._session is not None and not self._session.done:
                raise RuntimeError("stop the running session before loading another pipeline")
            started = time.perf_counter()
            wanted = {
                "asr": _key("asr", cfg.asr),
                "translator": _key("translator", cfg.translator),
                "tts": _key("tts", cfg.tts),
            }
            # Release what the new pipeline does not use before loading what it needs.
            for key in [k for k in self._cache if k not in wanted.values()]:
                logger.info("releasing %s", key)
                del self._cache[key]
                self._locks.pop(key, None)
            gc.collect()
            built = {}
            for i, (kind, backend) in enumerate(
                (("asr", cfg.asr), ("translator", cfg.translator), ("tts", cfg.tts))
            ):
                key = wanted[kind]
                if key not in self._cache:
                    progress(f"Loading {kind}: {backend.name}", i / 4)
                    self._cache[key] = registry.build(kind, backend.name, **backend.params)
                    self._locks[key] = lock_for(self._cache[key])
                built[kind] = self._cache[key]
            progress("Loading voice activity detector", 3 / 4)
            self.vad()
            if self._turn_kind == "smart_turn":
                try:
                    self.turn_detector()
                except Exception as exc:  # noqa: BLE001 - speculation still works on silence
                    logger.warning("Smart Turn unavailable (%s): turns end on silence only", exc)
                    self._turn_kind = None
            load_s = time.perf_counter() - started
            progress("Warming up models", 0.9)
            warm = time.perf_counter()
            self._warm_up(built["asr"], built["translator"], built["tts"], cfg)
            self._loaded = LoadedPipeline(
                cfg,
                built["asr"],
                built["translator"],
                built["tts"],
                load_s,
                time.perf_counter() - warm,
            )
            progress("Ready", 1.0)
            return self._loaded

    def _warm_up(self, asr: ASR, translator: Translator, tts: TTS, cfg: PipelineConfig) -> None:
        """One throwaway call per model. Also proves the language pair is supported, early."""
        rng = np.random.default_rng(0)
        noise = (0.01 * rng.standard_normal(asr.sample_rate)).astype(np.float32)
        with lock_for(asr):
            if isinstance(asr, WordTimestampASR):
                asr.transcribe_words(Audio(noise, asr.sample_rate), language=cfg.source_language)
            else:
                asr.transcribe(Audio(noise, asr.sample_rate), language=cfg.source_language)
        with lock_for(translator):
            translator.translate("Hello.", cfg.source_language, cfg.target_language)
        with lock_for(tts):
            tts.synthesize("OK.", cfg.target_language)
        vad = self.vad()
        vad.reset()
        vad(np.zeros(vad.frame_size, dtype=np.float32))
        vad.reset()

    def create_session(
        self,
        source: AudioSource,
        sink: AudioSink,
        streaming: StreamingConfig,
        bus: EventBus | None = None,
        realtime: bool = True,
        debug: bool = False,
    ) -> StreamingSession:
        with self._lock:
            if self._loaded is None:
                raise RuntimeError("load() a pipeline before creating a session")
            if self._session is not None and not self._session.done:
                raise RuntimeError("a session is already running; stop it first")
            p = self._loaded
            cfg = p.config
            self._session = StreamingSession(
                asr=p.asr,
                translator=p.translator,
                tts=p.tts,
                vad=self.vad(),
                turn_detector=self._turn if streaming.turn.speculate else None,
                source=source,
                sink=sink,
                cfg=streaming,
                source_language=cfg.source_language,
                target_language=cfg.target_language,
                bus=bus,
                realtime=realtime,
                debug=debug,
                locks={
                    "asr": self._locks[_key("asr", cfg.asr)],
                    "translator": self._locks[_key("translator", cfg.translator)],
                    "tts": self._locks[_key("tts", cfg.tts)],
                },
            )
            return self._session
