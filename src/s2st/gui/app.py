"""The desktop interpreter: `s2st gui` (or `s2st-gui`).

Threading rules, all of them load-bearing:

- The GUI thread never runs a model, never joins a worker, never opens a file
  of weights. Loading runs on a loader thread; `session.start()` and
  `session.wait()` run on helper threads. Results come back as Qt signals,
  which Qt delivers on the GUI thread (queued connections across threads).
- Pipeline events are published on worker threads. `EventPump` only appends
  them to a deque (thread-safe, O(1)); a 30 Hz QTimer drains it on the GUI
  thread and coalesces partial hypotheses, so a burst of events costs one
  repaint, never a flooded event loop.
- The level meter and metrics are pulled by timers (30 Hz, 5 Hz), not pushed.
- Language, models and devices are locked while a session or a load is in
  flight, so a session never mixes the state of two language pairs.
"""

from __future__ import annotations

import os
import sys
import threading
import traceback
from collections import deque
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from s2st.gui import theme
from s2st.gui.widgets import Collapsible, LevelMeter, StageChip, TranscriptView
from s2st.streaming.catalog import Catalog, PairEntry, language_name
from s2st.streaming.config import Profile, StreamingConfig, profile_config
from s2st.streaming.engine import LoadedPipeline, StreamingEngine
from s2st.streaming.messages import Event
from s2st.streaming.telemetry import EventBus
from s2st.streaming.text import is_unspaced

RTL = {"ar", "ary", "he", "fa", "ur"}
SourceFactory = Callable[[StreamingConfig], Any]
SinkFactory = Callable[[StreamingConfig], Any]

# (dotted key, label, kind, min, max, step, tooltip)
ADVANCED_FIELDS = [
    ("vad.threshold", "VAD threshold", float, 0.1, 0.95, 0.05, "Speech probability that starts speech"),  # noqa: E501
    ("vad.end_of_speech_ms", "Silence to end (ms)", int, 100, 2000, 50, "Pause that ends an utterance"),  # noqa: E501
    ("asr.min_interval_ms", "ASR interval (ms)", int, 100, 3000, 50, "Minimum time between ASR runs"),  # noqa: E501
    ("asr.agreement", "Local agreement n", int, 1, 5, 1, "Hypotheses that must agree before a word commits"),  # noqa: E501
    ("asr.min_commit_words", "Min commit words", int, 1, 10, 1, "Hold agreed text until it has this many words"),  # noqa: E501
    ("mt.max_wait_ms", "Translation deadline (ms)", int, 500, 10000, 250, "Pending text older than this is reconsidered"),  # noqa: E501
    ("tts.min_words", "TTS min words", int, 1, 10, 1, "Shortest phrase sent to speech synthesis"),
    ("tts.max_words", "TTS max words", int, 4, 40, 1, "Longest phrase before it is cut"),
    ("playback.prebuffer_ms", "Playback prebuffer (ms)", int, 0, 1000, 20, "Audio buffered before playing"),  # noqa: E501
    ("tts.max_speedup", "Max catch-up speed", float, 1.0, 1.5, 0.05, "Play faster (pitch kept) when behind"),  # noqa: E501
]  # fmt: skip


class EventPump:
    """Worker threads -> deque; GUI thread drains it. The only shared structure is the deque."""

    def __init__(self) -> None:
        self._events: deque[Event] = deque()

    def __call__(self, event: Event) -> None:  # any thread
        self._events.append(event)

    def drain(self) -> list[Event]:  # GUI thread
        out = []
        while self._events:
            out.append(self._events.popleft())
        return out


class Signals(QObject):
    progress = Signal(str, float)
    loaded = Signal(object)
    load_failed = Signal(str)
    started = Signal()
    start_failed = Signal(str)
    finished = Signal(str)


def _panel(title: str, body: QWidget) -> QFrame:
    frame = QFrame()
    frame.setObjectName("panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(6)
    label = QLabel(title.upper())
    label.setObjectName("panelTitle")
    layout.addWidget(label)
    layout.addWidget(body, 1)
    frame.title_label = label  # type: ignore[attr-defined]
    return frame


class MainWindow(QMainWindow):
    def __init__(
        self,
        catalogs: dict[str, Catalog],
        engine: StreamingEngine | None = None,
        source_factory: SourceFactory | None = None,
        sink_factory: SinkFactory | None = None,
        initial_models: str | None = None,
    ) -> None:
        super().__init__()
        self.catalogs = catalogs
        self.engine = engine or StreamingEngine()
        self.source_factory = source_factory
        self.sink_factory = sink_factory
        self.signals = Signals()
        self.session = None
        self.pump = EventPump()
        self._loading = False
        self._next_load: PairEntry | None = None
        self._pending_start = False
        self._speech = False
        self._loaded_key: tuple | None = None
        self._last_metrics: dict = {}

        self.setWindowTitle("Interpreter")
        self.resize(1080, 760)
        self.setMinimumSize(760, 560)
        self.setStyleSheet(theme.STYLESHEET)
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(33)  # ~30 Hz
        self._ui_timer.timeout.connect(self._tick)
        self._preload_timer = QTimer(self)
        self._preload_timer.setSingleShot(True)
        self._preload_timer.setInterval(700)
        self._preload_timer.timeout.connect(self._preload)
        self._build()
        self._connect()
        self._set_status("idle", "Select languages")
        self._populate_models(initial_models)
        self._ui_timer.start()

    # -- layout ---------------------------------------------------------------------------

    def _build(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(20, 16, 20, 14)
        outer.setSpacing(12)

        # Header
        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(0)
        title = QLabel("Interpreter")
        title.setObjectName("title")
        self.subtitle = QLabel("Local, real-time speech translation")
        self.subtitle.setObjectName("subtitle")
        titles.addWidget(title)
        titles.addWidget(self.subtitle)
        header.addLayout(titles)
        header.addStretch(1)
        self.status = QLabel()
        self.status.setObjectName("statusPill")
        header.addWidget(self.status)
        self.pin = QCheckBox("Always on top")
        header.addSpacing(10)
        header.addWidget(self.pin)
        outer.addLayout(header)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        outer.addWidget(self.progress)

        # Languages + models
        langs = QHBoxLayout()
        langs.setSpacing(10)
        self.source = QComboBox()
        self.target = QComboBox()
        for combo in (self.source, self.target):
            combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            combo.setMinimumWidth(180)
        self.swap = QPushButton("⇄")
        self.swap.setObjectName("swap")
        self.swap.setToolTip("Swap languages")
        self.models = QComboBox()
        self.models.setToolTip("Recommended: the models chosen by the M1 benchmark for each pair")
        langs.addWidget(self._labeled("From", self.source), 3)
        langs.addWidget(self.swap, 0, Qt.AlignmentFlag.AlignBottom)
        langs.addWidget(self._labeled("To", self.target), 3)
        langs.addSpacing(8)
        langs.addWidget(self._labeled("Models", self.models), 2)
        outer.addLayout(langs)

        # Devices
        devices = QHBoxLayout()
        devices.setSpacing(10)
        self.mic = QComboBox()
        self.speaker = QComboBox()
        devices.addWidget(self._labeled("Microphone", self.mic), 1)
        devices.addWidget(self._labeled("Output", self.speaker), 1)
        outer.addLayout(devices)

        # Meter + start
        action = QHBoxLayout()
        action.setSpacing(14)
        self.meter = LevelMeter()
        action.addWidget(self.meter, 1)
        self.start = QPushButton("Start")
        self.start.setObjectName("start")
        self.start.setCursor(Qt.CursorShape.PointingHandCursor)
        action.addWidget(self.start)
        outer.addLayout(action)

        # Stage chips
        chips = QHBoxLayout()
        chips.setSpacing(8)
        self.chips = {
            "listening": StageChip("Listening", theme.ACCENT_2),
            "speech": StageChip("Speech", theme.GREEN),
            "asr": StageChip("Recognizing", theme.ACCENT),
            "translate": StageChip("Translating", theme.PINK),
            "tts": StageChip("Synthesizing", theme.AMBER),
            "playback": StageChip("Playing", theme.GREEN),
        }
        for chip in self.chips.values():
            chips.addWidget(chip)
        chips.addStretch(1)
        self.latency = QLabel("Lag —")
        self.latency.setObjectName("latencyValue")
        self.latency.setToolTip(
            "Time from a source word being spoken to its translation starting to play"
        )
        chips.addWidget(self.latency)
        outer.addLayout(chips)

        # Transcripts
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setHandleWidth(10)
        split.setChildrenCollapsible(False)
        self.source_view = TranscriptView("What you say appears here…")
        self.target_view = TranscriptView("Its translation appears here…")
        self.source_panel = _panel("Source", self.source_view)
        self.target_panel = _panel("Translation", self.target_view)
        split.addWidget(self.source_panel)
        split.addWidget(self.target_panel)
        outer.addWidget(split, 1)

        # Footer metrics line
        self.footer = QLabel("")
        self.footer.setObjectName("latency")
        outer.addWidget(self.footer)

        # Advanced
        outer.addWidget(self._build_advanced())

    def _labeled(self, text: str, widget: QWidget) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        label = QLabel(text)
        label.setObjectName("hint")
        layout.addWidget(label)
        layout.addWidget(widget)
        return box

    def _build_advanced(self) -> QWidget:
        body = QWidget()
        grid = QGridLayout(body)
        grid.setContentsMargins(4, 4, 4, 4)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        self.profile = QComboBox()
        for p in Profile:
            self.profile.addItem(p.value.capitalize(), p.value)
        self.profile.setCurrentIndex(1)
        grid.addWidget(QLabel("Profile"), 0, 0)
        grid.addWidget(self.profile, 0, 1)
        self.profile_hint = QLabel("")
        self.profile_hint.setObjectName("hint")
        grid.addWidget(self.profile_hint, 0, 2, 1, 4)
        self.fields: dict[str, QSpinBox | QDoubleSpinBox] = {}
        for i, (key, label, kind, lo, hi, step, tip) in enumerate(ADVANCED_FIELDS):
            box = QDoubleSpinBox() if kind is float else QSpinBox()
            box.setRange(lo, hi)
            box.setSingleStep(step)
            if kind is float:
                box.setDecimals(2)
            box.setToolTip(tip)
            row, col = 1 + i // 3, (i % 3) * 2
            name = QLabel(label)
            name.setToolTip(tip)
            grid.addWidget(name, row, col)
            grid.addWidget(box, row, col + 1)
            self.fields[key] = box
        row = 1 + (len(ADVANCED_FIELDS) + 2) // 3
        self.agc = QCheckBox("Normalize input level")
        self.agc.setChecked(True)
        self.speaker_mode = QCheckBox("Speaker mode (no headphones)")
        self.speaker_mode.setToolTip(
            "Raises the VAD threshold while translation plays, so the microphone is less likely to "
            "re-transcribe it. Your speech is still captured. Headphones remain the reliable fix."
        )
        self.debug = QCheckBox("Show commit decisions")
        grid.addWidget(self.agc, row, 0, 1, 2)
        grid.addWidget(self.speaker_mode, row, 2, 1, 2)
        grid.addWidget(self.debug, row, 4, 1, 2)
        row += 1
        self.speculate = QCheckBox("Speculative turns (Smart Turn)")
        self.speculate.setToolTip(
            "At a short pause, translate and synthesize the end of the utterance ahead of time. "
            "It plays only once the turn is confirmed over (Smart Turn, or the silence); if you "
            "keep talking, it is discarded. Ends turns sooner, costs some wasted compute."
        )
        grid.addWidget(self.speculate, row, 0, 1, 3)
        self.metrics = QLabel("")
        self.metrics.setObjectName("hint")
        self.metrics.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.metrics.setWordWrap(True)
        grid.addWidget(self.metrics, row + 1, 0, 1, 6)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setMinimumHeight(140)
        self.log.setVisible(False)
        grid.addWidget(self.log, row + 2, 0, 1, 6)
        self._apply_profile()
        return Collapsible("Advanced settings && metrics", body)

    # -- wiring ---------------------------------------------------------------------------

    def _connect(self) -> None:
        s = self.signals
        s.progress.connect(self._on_progress)
        s.loaded.connect(self._on_loaded)
        s.load_failed.connect(self._on_load_failed)
        s.started.connect(self._on_started)
        s.start_failed.connect(self._on_start_failed)
        s.finished.connect(self._on_finished)
        self.models.currentIndexChanged.connect(self._on_models_changed)
        self.source.currentIndexChanged.connect(self._on_source_changed)
        self.target.currentIndexChanged.connect(self._on_pair_changed)
        self.swap.clicked.connect(self._swap)
        self.start.clicked.connect(self._on_start_clicked)
        self.profile.currentIndexChanged.connect(self._apply_profile)
        self.pin.toggled.connect(self._on_pin)
        self.debug.toggled.connect(self.log.setVisible)

    def _populate_models(self, initial: str | None) -> None:
        self.models.blockSignals(True)
        for name in self.catalogs:
            self.models.addItem(name, name)
        if initial and initial in self.catalogs:
            self.models.setCurrentIndex(list(self.catalogs).index(initial))
        self.models.blockSignals(False)
        self._populate_devices()
        self._on_models_changed()

    def _populate_devices(self) -> None:
        self.mic.clear()
        self.speaker.clear()
        try:
            from s2st.streaming.audio_io import list_devices

            inputs, outputs, din, dout = list_devices()
        except Exception as exc:  # no PortAudio, no devices: say so instead of failing later
            self.mic.addItem(f"No audio devices ({type(exc).__name__})", None)
            self.speaker.addItem("No audio devices", None)
            return
        for combo, items, default in ((self.mic, inputs, din), (self.speaker, outputs, dout)):
            combo.addItem("System default", None)
            for index, name in items:
                combo.addItem(name, index)
                if index == default:
                    combo.setItemText(combo.count() - 1, f"{name}  (default)")

    @property
    def catalog(self) -> Catalog:
        return self.catalogs[self.models.currentData()]

    def _on_models_changed(self) -> None:
        current = self.source.currentData()
        self.source.blockSignals(True)
        self.source.clear()
        for code in self.catalog.sources():
            self.source.addItem(language_name(code), code)
        idx = self.source.findData(current)
        self.source.setCurrentIndex(idx if idx >= 0 else max(0, self.source.findData("en")))
        self.source.blockSignals(False)
        self._on_source_changed()

    def _on_source_changed(self) -> None:
        current = self.target.currentData()
        self.target.blockSignals(True)
        self.target.clear()
        for code in self.catalog.targets(self.source.currentData() or ""):
            self.target.addItem(language_name(code), code)
        idx = self.target.findData(current)
        default = self.target.findData("fr")
        self.target.setCurrentIndex(idx if idx >= 0 else max(0, default))
        self.target.blockSignals(False)
        self._on_pair_changed()

    def _on_pair_changed(self) -> None:
        entry = self._entry()
        if entry is None:
            self.subtitle.setText("This pair is not available")
            return
        self.subtitle.setText(
            f"{language_name(entry.source)} → {language_name(entry.target)}  ·  {entry.summary}"
        )
        self.source_view.set_rtl(entry.source in RTL)
        self.target_view.set_rtl(entry.target in RTL)
        self.source_panel.title_label.setText(language_name(entry.source).upper())
        self.target_panel.title_label.setText(language_name(entry.target).upper())
        if self._key(entry) == self._loaded_key:
            self._set_status("ready", "Ready")
        else:
            self._set_status("idle", "Models not loaded")
            self._preload_timer.start()

    def _swap(self) -> None:
        src, tgt = self.source.currentData(), self.target.currentData()
        if self.catalog.get(tgt, src) is None:
            self._set_status(
                "error", f"No pipeline for {language_name(tgt)} → {language_name(src)}"
            )
            return
        self.source.setCurrentIndex(self.source.findData(tgt))
        self.target.setCurrentIndex(self.target.findData(src))

    def _entry(self) -> PairEntry | None:
        return self.catalog.get(self.source.currentData(), self.target.currentData())

    @staticmethod
    def _key(entry: PairEntry) -> tuple:
        return (entry.source, entry.target, str(entry.path))

    def _apply_profile(self) -> None:
        cfg = profile_config(self.profile.currentData())
        for key, box in self.fields.items():
            section, name = key.split(".")
            box.setValue(getattr(getattr(cfg, section), name))
        self.profile_hint.setText({
            "fast": "Earliest safe commits, shorter buffers. Expect more segmentation errors.",
            "balanced": "Default: responsiveness, stability and natural speech in balance.",
            "quality": "More context before committing. Slower, more accurate.",
        }[self.profile.currentData()])  # fmt: skip

    def streaming_config(self) -> StreamingConfig:
        overrides: dict[str, Any] = {key: box.value() for key, box in self.fields.items()}
        overrides["vad.agc"] = self.agc.isChecked()
        overrides["vad.echo_threshold_boost"] = 0.2 if self.speaker_mode.isChecked() else 0.0
        overrides["turn.speculate"] = self.speculate.isChecked()
        return profile_config(self.profile.currentData(), overrides)

    def _on_pin(self, on: bool) -> None:
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on)
        self.show()

    # -- status ---------------------------------------------------------------------------

    def _set_status(self, state: str, text: str) -> None:
        color = theme.STATUS_COLORS.get(state, theme.MUTED)
        self.status.setText(f"●  {text}")
        self.status.setStyleSheet(
            f"#statusPill {{ color: {color}; background: {theme.PANEL};"
            f" border: 1px solid {theme.BORDER}; }}"
        )
        self.status_state = state

    def _lock_inputs(self, locked: bool) -> None:
        for w in (
            self.source,
            self.target,
            self.swap,
            self.models,
            self.mic,
            self.speaker,
            self.profile,
            self.agc,
            self.speaker_mode,
            self.speculate,
            *self.fields.values(),
        ):
            w.setEnabled(not locked)

    # -- loading --------------------------------------------------------------------------

    def _preload(self) -> None:
        if self.session is None and not self._loading:
            entry = self._entry()
            if entry is not None and self._key(entry) != self._loaded_key:
                self._load(entry)

    def _load(self, entry: PairEntry) -> None:
        if self._loading:
            self._next_load = entry
            return
        self._loading = True
        self._lock_inputs(True)
        self.start.setEnabled(self._pending_start)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self._set_status("loading", "Loading models…")

        def work() -> None:
            try:
                cfg = entry.config()
                loaded = self.engine.load(cfg, lambda m, f: self.signals.progress.emit(m, f))
                self.signals.loaded.emit((entry, loaded))
            except Exception as exc:
                self.signals.load_failed.emit(
                    f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=3)}"
                )

        threading.Thread(target=work, name="model-loader", daemon=True).start()

    def _on_progress(self, message: str, fraction: float) -> None:
        self.progress.setValue(int(fraction * 100))
        self._set_status("loading", message)

    def _on_loaded(self, payload: tuple[PairEntry, LoadedPipeline]) -> None:
        entry, loaded = payload
        self._loading = False
        self._loaded_key = self._key(entry)
        self.progress.setVisible(False)
        caps = (
            ", ".join(k.replace("_", " ") for k, v in loaded.capabilities.items() if v)
            or "batch only"
        )
        self._log(
            f"loaded {entry.summary} in {loaded.load_s:.1f}s "
            f"(+{loaded.warmup_s:.1f}s warm-up); {caps}"
        )
        nxt, self._next_load = self._next_load, None
        if nxt is not None and self._key(nxt) != self._loaded_key and not self._pending_start:
            self._load(nxt)
            return
        self._lock_inputs(False)
        self.start.setEnabled(True)
        current = self._entry()
        if current is not None and self._key(current) == self._loaded_key:
            self._set_status("ready", "Ready")
            if self._pending_start:
                self._pending_start = False
                self._begin_session()
        else:
            self._pending_start = False
            self._on_pair_changed()

    def _on_load_failed(self, message: str) -> None:
        self._loading = False
        self._pending_start = False
        self._loaded_key = None
        self.progress.setVisible(False)
        self._lock_inputs(False)
        self.start.setEnabled(True)
        self._set_status("error", "Could not load models")
        self._log("load failed: " + message)
        QMessageBox.warning(self, "Could not load models", message[:2000])

    # -- session --------------------------------------------------------------------------

    def _on_start_clicked(self) -> None:
        if self.session is not None:
            if self.session.state in ("stopping",):
                self.session.cancel()  # second press: abort
                self._set_status("stopping", "Aborting…")
            else:
                self.session.stop()
                self.start.setText("Abort")
                self._set_status("stopping", "Finishing translation…")
            return
        entry = self._entry()
        if entry is None:
            return
        if self._key(entry) != self._loaded_key or self._loading:
            self._pending_start = True
            self.start.setText("Loading…")
            self.start.setEnabled(False)
            if not self._loading:
                self._load(entry)
            else:
                self._next_load = entry
            return
        self._begin_session()

    def _begin_session(self) -> None:
        cfg = self.streaming_config()
        try:
            if self.source_factory is not None:
                source = self.source_factory(cfg)
            else:
                from s2st.streaming.audio_io import MicrophoneSource

                source = MicrophoneSource(self.mic.currentData(), cfg.capture_block_ms)
            if self.sink_factory is not None:
                sink = self.sink_factory(cfg)
            else:
                from s2st.streaming.audio_io import SoundDeviceSink

                sink = SoundDeviceSink(self.speaker.currentData(), cfg.playback.block_ms)
            bus = EventBus()
            self.pump = EventPump()
            bus.subscribe(self.pump)
            self.session = self.engine.create_session(
                source, sink, cfg, bus, debug=self.debug.isChecked()
            )
        except Exception as exc:
            self._on_start_failed(f"{type(exc).__name__}: {exc}")
            return
        self._lock_inputs(True)
        self.start.setEnabled(False)
        self.source_view.clear_all()
        self.target_view.clear_all()
        self._speech = False
        session = self.session

        def work() -> None:
            try:
                session.start()
            except Exception as exc:
                self.signals.start_failed.emit(f"{type(exc).__name__}: {exc}")
                session.cancel()
                return
            self.signals.started.emit()
            session.wait()
            self.signals.finished.emit(session.state)

        threading.Thread(target=work, name="session-runner", daemon=True).start()

    def _on_started(self) -> None:
        self.start.setEnabled(True)
        self.start.setText("Stop")
        self.start.setProperty("running", True)
        self.start.style().polish(self.start)
        self.meter.set_active(True)
        self.chips["listening"].set_active(True)
        self._set_status("listening", "Listening")

    def _on_start_failed(self, message: str) -> None:
        self.session = None
        self._lock_inputs(False)
        self.start.setEnabled(True)
        self._set_status("error", "Could not start")
        self._log("start failed: " + message)
        QMessageBox.warning(self, "Could not start", message)

    def _on_finished(self, state: str) -> None:
        session = self.session
        self.session = None
        self._tick()  # show the last events
        self.start.setText("Start")
        self.start.setProperty("running", False)
        self.start.style().polish(self.start)
        self.start.setEnabled(True)
        self._lock_inputs(False)
        self.meter.set_active(False)
        for chip in self.chips.values():
            chip.set_active(False, hold_ms=0)
        if state == "failed" and session is not None:
            self._set_status("error", f"Error in {session.failed_stage.value}")
        else:
            self._set_status("ready", "Ready")
        if session is not None:
            s = session.telemetry.summary()
            lag = s["series"].get("source_to_playback_s", {})
            if lag.get("p50") is not None:
                self._log(
                    f"session {state}: lag p50 {lag['p50']:.2f}s p95 {lag['p95']:.2f}s, "
                    f"underruns {int(s['counters'].get('playback_underruns', 0))}"
                )

    # -- the 30 Hz tick ---------------------------------------------------------------------

    def _tick(self) -> None:
        session = self.session
        if session is not None and session.state not in ("stopped", "cancelled", "failed"):
            speech = session.vad_worker.segmenter.in_speech
            self.meter.push(session.input_level, speech)
        events = self.pump.drain()
        if not events:
            return
        entry = self._entry()
        src_join = "" if entry and is_unspaced(entry.source) else " "
        tgt_join = "" if entry and is_unspaced(entry.target) else " "
        partial_src = partial_tgt = None
        for e in events:
            d = e.data
            k = e.kind
            if k == "partial_transcript":
                partial_src = d.get("provisional", "")
            elif k == "transcript_commit":
                self.source_view.commit(d.get("text", ""), partial_src or "", src_join)
                if d.get("endpoint") in ("silence", "stop"):
                    self.source_view.paragraph()
                    partial_src = ""
            elif k == "partial_translation":
                partial_tgt = d.get("provisional", "")
            elif k == "translation_commit":
                self.target_view.commit(d.get("text", ""), "", tgt_join)
                if d.get("utterance_end"):
                    self.target_view.paragraph()
            elif k == "speech_start":
                self.chips["speech"].set_active(True)
            elif k == "speech_end":
                self.chips["speech"].set_active(False)
            elif k == "activity":
                chip = self.chips.get(e.stage.value)
                if chip is not None:
                    chip.set_active(bool(d.get("active")))
            elif k == "playback_start" and d.get("lag_s") is not None:
                self._show_lag(d["lag_s"])
            elif k == "metrics":
                self._last_metrics = d
                self._show_metrics(d)
            elif k == "error":
                self._set_status("error", f"Error in {e.stage.value}")
                self._log(f"ERROR {e.stage.value}: {d.get('message')}")
            elif k == "decision" and (
                self.debug.isChecked() or d.get("action") in ("conflict", "warning", "discarded")
            ):
                detail = d.get("committed") or d.get("text") or d.get("units") or ""
                self._log(f"{e.stage.value:<9} {d.get('action'):<10} {d.get('reason')}  {detail}")
            elif k == "turn" and self.debug.isChecked():
                p = d.get("probability")
                verdict = "" if p is None else f"  P(complete)={p:.2f}"
                by = f"  by {d['by']}" if d.get("by") else ""
                self._log(f"{'turn':<9} {d.get('action'):<10} #{d.get('turn_id')}{verdict}{by}")
            elif k == "state" and d.get("state") == "stopping":
                self.chips["listening"].set_active(False)
        if partial_src is not None:
            self.source_view.set_provisional(partial_src, src_join)
        if partial_tgt is not None:
            self.target_view.set_provisional(partial_tgt, tgt_join)

    def _show_lag(self, lag: float) -> None:
        color = theme.GREEN if lag < 2.0 else theme.AMBER if lag < 4.0 else theme.RED
        self.latency.setText(f"Lag {lag:.1f} s")
        self.latency.setStyleSheet(f"color: {color};")

    def _show_metrics(self, m: dict) -> None:
        def ms(v):
            return "—" if v is None else f"{v * 1000:.0f} ms"

        self.footer.setText(
            f"ASR {ms(m.get('asr_last_s'))} every {ms(m.get('asr_interval_s'))}   ·   "
            f"MT {ms(m.get('mt_last_s'))}   ·   TTS {ms(m.get('tts_last_s'))}   ·   "
            f"buffer {m.get('playback_buffer_s', 0):.1f} s   ·   underruns {m.get('underruns', 0)}"
        )
        queues = m.get("queues", {})
        parts = [
            f"{name}: {q.depth} ({q.oldest_age_s * 1000:.0f} ms)" for name, q in queues.items()
        ]
        lag = m.get("lag_p50_s")
        mem = m.get("memory_mb")
        self.metrics.setText(
            "Queues (depth, oldest)  "
            + "   ".join(parts)
            + (f"\nLag p50 {lag:.2f} s" if lag is not None else "\nLag p50 —")
            + (f"   ·   memory {mem:.0f} MB" if mem else "")
        )

    def _log(self, line: str) -> None:
        self.log.appendPlainText(line)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.session is not None:
            self.session.cancel()
            self.session.wait(timeout=3.0)
        super().closeEvent(event)


def build_catalogs(configs: str | None, simulation_first: bool) -> dict[str, Catalog]:
    recommended = Catalog.from_directory(configs)
    languages = recommended.sources() or ["en", "fr", "es", "de", "it", "pt", "ja", "zh"]
    catalogs = {
        "Recommended models": recommended,
        "Simulation (no models)": Catalog.simulation(languages),
    }
    if not len(recommended):
        del catalogs["Recommended models"]
    if simulation_first:
        catalogs = dict(reversed(list(catalogs.items())))
    return catalogs


def main(configs: str | None = None, simulation: bool = False) -> int:
    if _repo_cache().is_dir():  # the repo keeps its weights in .model-cache (see README)
        os.environ.setdefault("HF_HUB_CACHE", str(_repo_cache()))
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Interpreter")
    app.setStyle("Fusion")
    window = MainWindow(build_catalogs(configs, simulation))
    window.show()
    return app.exec()


def _repo_cache():
    from pathlib import Path

    return Path(__file__).resolve().parents[3] / ".model-cache" / "huggingface"


if __name__ == "__main__":
    sys.exit(main())
