"""The desktop app, headless (Qt offscreen): wiring, locking, and responsiveness under inference."""

from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QElapsedTimer, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from s2st.backends.fake import tone_speech  # noqa: E402
from s2st.config import BackendConfig, PipelineConfig  # noqa: E402
from s2st.gui.app import MainWindow  # noqa: E402
from s2st.streaming.audio_io import RecordingSink, WavFileSource  # noqa: E402
from s2st.streaming.catalog import Catalog, PairEntry  # noqa: E402
from s2st.streaming.engine import StreamingEngine  # noqa: E402


class SlowToneEntry(PairEntry):
    """Simulation entry whose ASR is slow: inference takes 60 % of real time."""

    def config(self) -> PipelineConfig:
        return PipelineConfig(
            source_language=self.source,
            target_language=self.target,
            asr=BackendConfig(name="fake_tones", params={"rtf": 0.6}),
            translator=BackendConfig(name="fake", params={"seconds_per_word": 0.05}),
            tts=BackendConfig(name="fake", params={"rtf": 0.3}),
        )


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def make_window(app, words):
    audio = tone_speech(words).samples
    catalog = Catalog(
        [
            SlowToneEntry("fr", "en", None, "slow fakes"),
            SlowToneEntry("en", "fr", None, "slow fakes"),
        ]
    )
    window = MainWindow(
        {"Test": catalog},
        engine=StreamingEngine(vad="energy"),
        source_factory=lambda cfg: WavFileSource.from_array(
            audio, 16_000, realtime=True, speed=2.0
        ),
        sink_factory=lambda cfg: RecordingSink(24_000, realtime=True),
    )
    window.show()
    return window


def wait_until(app, predicate, timeout=60.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_languages_come_from_the_catalog(app) -> None:
    w = make_window(app, [0])
    sources = [w.source.itemData(i) for i in range(w.source.count())]
    assert sorted(sources) == ["en", "fr"]
    w.source.setCurrentIndex(w.source.findData("fr"))
    assert [w.target.itemData(i) for i in range(w.target.count())] == ["en"]
    w.close()


def test_session_runs_ui_stays_responsive_and_inputs_are_locked(app) -> None:
    w = make_window(app, list(range(20)) + [None] + list(range(20, 28)))
    w.source.setCurrentIndex(w.source.findData("fr"))
    assert wait_until(app, lambda: w.status_state in ("ready", "idle", "loading"))
    w.start.click()  # loads (on a thread), then starts
    assert wait_until(app, lambda: w.session is not None and w.start.text() == "Stop", 30)
    assert not w.source.isEnabled() and not w.target.isEnabled() and not w.models.isEnabled()

    # Measure the GUI thread's responsiveness while the (slow) models run on workers.
    gaps = []
    clock = QElapsedTimer()
    clock.start()
    last = [clock.elapsed()]

    def beat():
        now = clock.elapsed()
        gaps.append(now - last[0])
        last[0] = now

    timer = QTimer()
    timer.timeout.connect(beat)
    timer.start(10)
    assert wait_until(app, lambda: w.session is None, 90)
    timer.stop()

    assert w.source.isEnabled()  # unlocked again
    print(f"max GUI stall {max(gaps)} ms over {len(gaps)} beats")
    assert max(gaps) < 250, f"GUI thread blocked for {max(gaps)} ms"
    text = w.source_view.toPlainText()
    assert "w0" in text and "w27," in text
    assert "w27_en," in w.target_view.toPlainText()
    w.close()


def test_stop_returns_immediately(app) -> None:
    w = make_window(app, list(range(40)))
    w.source.setCurrentIndex(w.source.findData("fr"))
    w.start.click()
    assert wait_until(app, lambda: w.session is not None and w.start.text() == "Stop", 30)
    wait_until(app, lambda: False, 1.0)
    t = time.monotonic()
    w.start.click()  # graceful stop
    w.start.click()  # abort
    assert time.monotonic() - t < 0.2
    assert wait_until(app, lambda: w.session is None, 60)
    assert w.status_state == "ready"
    w.close()
