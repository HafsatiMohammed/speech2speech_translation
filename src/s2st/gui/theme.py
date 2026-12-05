"""Colours and the application stylesheet (dark, rounded, one violet-to-cyan accent)."""

BG_TOP = "#0d1017"
BG_BOTTOM = "#141a26"
PANEL = "#171c27"
PANEL_DEEP = "#11151e"
BORDER = "#262d3d"
CHIP_IDLE = "#1b2130"
TEXT = "#e8eaf2"
MUTED = "#8a93a8"
PROVISIONAL = "#6f7a91"
ACCENT = "#7c5cff"
ACCENT_2 = "#22d3ee"
GREEN = "#34d399"
AMBER = "#fbbf24"
RED = "#f87171"
PINK = "#f472b6"

STYLESHEET = f"""
QWidget {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, #root {{
    background: qlineargradient(x1:0, y1:0, x2:0.4, y2:1, stop:0 {BG_TOP}, stop:1 {BG_BOTTOM});
}}
#title {{ font-size: 18px; font-weight: 700; letter-spacing: 0.3px; }}
#subtitle {{ color: {MUTED}; font-size: 12px; }}
#panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 16px; }}
#panelTitle {{ color: {MUTED}; font-size: 11px; font-weight: 700; letter-spacing: 1.2px; }}
QComboBox {{
    background: {PANEL_DEEP}; border: 1px solid {BORDER}; border-radius: 10px;
    padding: 7px 12px; min-height: 20px;
}}
QComboBox:hover {{ border-color: {ACCENT}; }}
QComboBox:disabled {{ color: {MUTED}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px;
    selection-background-color: {ACCENT}; outline: none; padding: 4px;
}}
QPushButton {{
    background: {PANEL_DEEP}; border: 1px solid {BORDER}; border-radius: 10px; padding: 7px 14px;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {MUTED}; border-color: {BORDER}; }}
#swap {{ border-radius: 18px; min-width: 36px; max-width: 36px; min-height: 36px; max-height: 36px;
         font-size: 16px; padding: 0; }}
#start {{
    border: none; border-radius: 22px; min-height: 44px; min-width: 150px;
    font-size: 15px; font-weight: 700;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {ACCENT}, stop:1 {ACCENT_2});
    color: white;
}}
#start:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #8f74ff, stop:1 #47dcf2);
}}
#start[running="true"] {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #ef4444, stop:1 #f472b6);
}}
#start:disabled {{ background: {BORDER}; color: {MUTED}; }}
#statusPill {{ border-radius: 12px; padding: 4px 12px; font-weight: 600; font-size: 12px; }}
#latency {{ color: {MUTED}; font-size: 12px; }}
#latencyValue {{ font-size: 13px; font-weight: 700; }}
QTextEdit {{ background: transparent; border: none; selection-background-color: {ACCENT}; }}
QPlainTextEdit {{ background: {PANEL_DEEP}; border: 1px solid {BORDER}; border-radius: 10px;
                  font-family: Menlo, monospace; font-size: 11px; color: {MUTED}; }}
QToolButton#collapsible {{ border: none; color: {MUTED}; font-weight: 600; padding: 4px 2px; }}
QToolButton#collapsible:hover {{ color: {TEXT}; }}
QCheckBox {{ spacing: 8px; color: {MUTED}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 5px; border: 1px solid {BORDER};
                        background: {PANEL_DEEP}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QSpinBox, QDoubleSpinBox {{
    background: {PANEL_DEEP}; border: 1px solid {BORDER}; border-radius: 8px; padding: 4px 8px;
}}
QLabel#hint {{ color: {MUTED}; font-size: 11px; }}
QTableWidget {{ background: {PANEL_DEEP}; border: 1px solid {BORDER}; border-radius: 10px;
                gridline-color: {BORDER}; font-size: 11px; }}
QHeaderView::section {{
    background: {PANEL}; color: {MUTED}; border: none; padding: 4px; font-size: 11px;
}}
QProgressBar {{ background: {PANEL_DEEP}; border: none; border-radius: 3px; max-height: 6px; }}
QProgressBar::chunk {{ border-radius: 3px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT}, stop:1 {ACCENT_2}); }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 4px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
"""

STATUS_COLORS = {
    "loading": AMBER,
    "ready": GREEN,
    "listening": ACCENT_2,
    "stopping": AMBER,
    "error": RED,
    "idle": MUTED,
}
