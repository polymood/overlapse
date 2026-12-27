"""Colours. Neutral greys, so that the picture's colours are judged against nothing coloured."""
from PySide6.QtGui import QColor, QPalette

ACCENT = "#ff9f43"
GOOD = "#58c48d"
DARK = "#26282b"
DARK_RGB = (38, 40, 43)
MUTED_TEXT = "#b9bab8"

STYLE_SHEET = f"""
QWidget#rail {{ background: {DARK}; }}
QPushButton#step {{ border: 0; border-left: 3px solid transparent; border-radius: 0; padding: 12px 16px;
                    text-align: left; color: {MUTED_TEXT}; background: transparent; }}
QPushButton#step:hover:enabled {{ background: #2e3033; }}
QPushButton#step:focus {{ background: #3a3c3f; }}
QPushButton#step:checked {{ background: #323437; border-left-color: {ACCENT}; color: #ffffff; font-weight: 600; }}
QPushButton#step:disabled {{ color: #6b6d70; }}
QLabel#title {{ font-size: 15pt; font-weight: 600; }}
QLabel#heading {{ font-weight: 600; padding-top: 12px; }}
QLabel#note, QLabel#status {{ color: {MUTED_TEXT}; }}
QLabel#empty {{ background: {DARK}; color: {MUTED_TEXT}; font-size: 14pt; }}
QPushButton#tool {{ padding: 6px 10px; }}
QPushButton#tool:checked {{ background: #6b4a22; border: 1px solid {ACCENT}; border-radius: 4px; }}
QPushButton#primary {{ background: {ACCENT}; border: 1px solid {ACCENT}; border-radius: 4px; color: #1d1d1d;
                       font-weight: 600; padding: 9px 12px; }}
QPushButton#primary:hover {{ background: #ffb266; }}
QPushButton#primary:focus {{ border-color: #ffffff; }}
QPushButton#primary:disabled {{ background: #3a3c3f; border-color: #46484b; color: #77797c; }}
QProgressBar {{ background: {DARK}; border: 0; border-radius: 3px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
"""


def use_dark_style(app):
    app.setStyle("Fusion")
    role = QPalette.ColorRole
    palette = QPalette()
    for which, colour in {
        role.Window: "#323437", role.WindowText: "#e8e8e6",
        role.Base: DARK, role.AlternateBase: "#2e3033", role.Text: "#e8e8e6",
        role.Button: "#44474b", role.ButtonText: "#e8e8e6",
        role.ToolTipBase: DARK, role.ToolTipText: "#e8e8e6",
        role.Highlight: "#a8651f", role.HighlightedText: "#ffffff",
        role.PlaceholderText: "#8d8f92", role.Accent: ACCENT,
    }.items():
        palette.setColor(which, QColor(colour))
    for which in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, which, QColor("#77797c"))
    app.setPalette(palette)
