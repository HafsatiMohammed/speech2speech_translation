"""Custom widgets: level meter, transcript view, stage chips, collapsible section."""

from __future__ import annotations

from collections import deque

from PySide6.QtCore import Property, QEasingCurve, QPropertyAnimation, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QSizePolicy,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from s2st.gui import theme


class LevelMeter(QWidget):
    """Scrolling bar waveform of the input level; bars glow in the accent while speech is detected.

    It never receives audio: the owner pushes one (level, speech) sample per tick
    from a timer, so painting cost is fixed whatever the audio rate.
    """

    def __init__(self, bars: int = 72, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._levels: deque[tuple[float, bool]] = deque([(0.0, False)] * bars, maxlen=bars)
        self.setMinimumHeight(56)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._active = False

    def set_active(self, active: bool) -> None:
        self._active = active
        if not active:
            self._levels.extend([(0.0, False)] * self._levels.maxlen)
        self.update()

    def push(self, level: float, speech: bool) -> None:
        # Perceptual scale: -60 dBFS -> 0, -6 dBFS -> 1.
        import math

        db = 20 * math.log10(max(level, 1e-6))
        self._levels.append((min(1.0, max(0.0, (db + 60) / 54)), speech))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect().adjusted(1, 1, -1, -1)
        bg = QPainterPath()
        bg.addRoundedRect(QRectF(r), 14, 14)
        p.fillPath(bg, QColor(theme.PANEL_DEEP))
        n = len(self._levels)
        w = r.width() / n
        mid = r.center().y()
        for i, (lvl, speech) in enumerate(self._levels):
            h = max(2.0, lvl * (r.height() - 14))
            x = r.left() + i * w + w * 0.2
            bar = QRectF(x, mid - h / 2, max(1.5, w * 0.6), h)
            if speech:
                grad = QLinearGradient(bar.topLeft(), bar.bottomLeft())
                grad.setColorAt(0, QColor(theme.ACCENT_2))
                grad.setColorAt(1, QColor(theme.ACCENT))
                brush = QBrush(grad)
            else:
                c = QColor(theme.MUTED if self._active else theme.BORDER)
                c.setAlphaF(0.35 + 0.65 * (i / n))
                brush = QBrush(c)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(brush)
            p.drawRoundedRect(bar, 1.5, 1.5)
        p.end()


class TranscriptView(QTextEdit):
    """Committed text in full colour; provisional text as a grey italic tail, replaced in place.

    Updates touch only the tail of the document (no rebuild per hypothesis), and
    the view follows new text only if the user was already at the bottom, so
    scrolling back to read is not yanked away.
    """

    def __init__(self, placeholder: str, rtl: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setPlaceholderText(placeholder)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.document().setDocumentMargin(14)
        f = QFont(self.font())
        f.setPointSizeF(f.pointSizeF() * 1.28)
        self.setFont(f)
        self._committed = QTextCharFormat()
        self._committed.setForeground(QColor(theme.TEXT))
        self._provisional = QTextCharFormat()
        self._provisional.setForeground(QColor(theme.PROVISIONAL))
        self._provisional.setFontItalic(True)
        self._tail_start = 0
        self._needs_space = False
        self.set_rtl(rtl)

    def set_rtl(self, rtl: bool) -> None:
        self.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft if rtl else Qt.LayoutDirection.LeftToRight
        )

    def _at_bottom(self) -> bool:
        bar = self.verticalScrollBar()
        return bar.value() >= bar.maximum() - 4

    def _replace_tail(self, committed: str, provisional: str) -> None:
        follow = self._at_bottom()
        cursor = QTextCursor(self.document())
        cursor.setPosition(self._tail_start)
        cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
        cursor.removeSelectedText()
        if committed:
            cursor.insertText(committed, self._committed)
            self._tail_start = cursor.position()
        if provisional:
            cursor.insertText(provisional, self._provisional)
        if follow:
            self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    def _spaced(self, text: str, joiner: str) -> str:
        if not text:
            return ""
        prefix = joiner if self._needs_space and joiner else ""
        return prefix + text

    def commit(self, text: str, provisional: str = "", joiner: str = " ") -> None:
        if text:
            self._replace_tail(self._spaced(text, joiner), "")
            self._needs_space = True
        self.set_provisional(provisional, joiner)

    def set_provisional(self, text: str, joiner: str = " ") -> None:
        self._replace_tail("", self._spaced(text, joiner) if text else "")

    def paragraph(self) -> None:
        """End the current utterance: next text starts on a new paragraph."""
        self._replace_tail("\n\n" if self._needs_space else "", "")
        self._needs_space = False

    def clear_all(self) -> None:
        self.clear()
        self._tail_start = 0
        self._needs_space = False


class StageChip(QLabel):
    """A pill that fades between idle and active. Several can be active at once."""

    def __init__(self, text: str, color: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._color = QColor(color)
        self._amount = 0.0
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(26)
        self.setContentsMargins(12, 2, 12, 2)
        self._anim = QPropertyAnimation(self, b"amount", self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hold = QTimer(self)  # keep a flash visible for a moment even if the work was instant
        self._hold.setSingleShot(True)
        self._hold.timeout.connect(lambda: self._animate(0.0))
        self._target = False
        self._apply()

    def get_amount(self) -> float:
        return self._amount

    def set_amount(self, v: float) -> None:
        self._amount = v
        self._apply()

    amount = Property(float, get_amount, set_amount)

    def _apply(self) -> None:
        a = self._amount
        idle = QColor(theme.CHIP_IDLE)
        bg = QColor(
            int(idle.red() + (self._color.red() - idle.red()) * a * 0.28),
            int(idle.green() + (self._color.green() - idle.green()) * a * 0.28),
            int(idle.blue() + (self._color.blue() - idle.blue()) * a * 0.28),
        )
        fg = QColor(theme.MUTED) if a < 0.5 else self._color.lighter(130)
        border = QColor(self._color) if a > 0.05 else QColor(theme.BORDER)
        border.setAlphaF(0.25 + 0.6 * a if a > 0.05 else 1.0)
        self.setStyleSheet(
            f"QLabel {{ background: {bg.name()}; color: {fg.name()}; border-radius: 13px;"
            f" border: 1px solid {border.name(QColor.NameFormat.HexArgb)}; font-weight: 600;"
            f" font-size: 11.5px; padding: 2px 12px; }}"
        )

    def _animate(self, to: float) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._amount)
        self._anim.setEndValue(to)
        self._anim.start()

    def set_active(self, active: bool, hold_ms: int = 250) -> None:
        if active == self._target:
            return
        self._target = active
        if active:
            self._hold.stop()
            self._animate(1.0)
        else:
            self._hold.start(hold_ms)


class Collapsible(QWidget):
    """A header button that shows or hides its body (animated height)."""

    def __init__(self, title: str, body: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.button = QToolButton(self)
        self.button.setText(title)
        self.button.setCheckable(True)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setArrowType(Qt.ArrowType.RightArrow)
        self.button.setObjectName("collapsible")
        self.body = body
        self.body.setMaximumHeight(0)
        self.body.setVisible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.body)
        self._anim = QPropertyAnimation(self.body, b"maximumHeight", self)
        self._anim.setDuration(220)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.finished.connect(self._done)
        self.button.toggled.connect(self.set_open)

    def set_open(self, open_: bool) -> None:
        self.button.setArrowType(Qt.ArrowType.DownArrow if open_ else Qt.ArrowType.RightArrow)
        self._anim.stop()
        if open_:
            self.body.setVisible(True)
        target = self.body.sizeHint().height() if open_ else 0
        self._anim.setStartValue(self.body.maximumHeight() if self.body.isVisible() else 0)
        self._anim.setEndValue(target)
        self._open = open_
        self._anim.start()

    def _done(self) -> None:
        if getattr(self, "_open", False):
            self.body.setMaximumHeight(16_777_215)  # let it grow with its content
        else:
            self.body.setVisible(False)
