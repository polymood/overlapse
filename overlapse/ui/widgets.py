"""Small building blocks shared by the panels."""
from contextlib import contextmanager

import cv2
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QListWidget,
                               QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

from .canvas import to_qimage


@contextmanager
def silenced(*widgets):
    """Change widgets without them reporting it as something the user did."""
    before = [widget.blockSignals(True) for widget in widgets]
    try:
        yield
    finally:
        for widget, blocked in zip(widgets, before):
            widget.blockSignals(blocked)


def size_text(width, height):
    megapixels = width * height / 1e6
    decimals = 0 if megapixels >= 100 else 1 if megapixels >= 1 else 2
    return f"{width} x {height} px, {megapixels:.{decimals}f} MP"


def label(text, style="note"):
    """style: title, heading, note or status."""
    widget = QLabel(text)
    widget.setObjectName(style)
    widget.setWordWrap(style != "status")
    return widget


def button(text, clicked=None, primary=False, tip=""):
    widget = QPushButton(text)
    widget.setMinimumHeight(32)
    widget.setToolTip(tip)
    if primary:
        widget.setObjectName("primary")
    if clicked:
        widget.clicked.connect(lambda _: clicked())
    return widget


def choice(name, options, changed):
    widget = QComboBox()
    widget.setAccessibleName(name)
    widget.addItems(options)
    widget.currentIndexChanged.connect(changed)
    return widget


def list_box(name, row_changed=None):
    widget = QListWidget()
    widget.setAccessibleName(name)
    if row_changed:
        widget.currentRowChanged.connect(lambda _: row_changed())
    return widget


def picture_icon(image):
    """List icon of a BGR picture."""
    height, width = image.shape[:2]
    thumbnail = cv2.resize(image, (168, max(1, 168 * height // width)), interpolation=cv2.INTER_AREA)
    pixmap, icon = QPixmap.fromImage(to_qimage(thumbnail[..., ::-1])), QIcon()
    for mode in (QIcon.Normal, QIcon.Selected):         # same picture when selected, not tinted
        icon.addPixmap(pixmap, mode)
    return icon


def number_box(name, low, high, step, suffix, changed):
    widget = QDoubleSpinBox(minimum=low, maximum=high, singleStep=step, suffix=suffix, decimals=1)
    widget.setAccessibleName(name)
    widget.valueChanged.connect(changed)
    return widget


class Slider(QWidget):
    """Named slider with its value next to the name. Double-clicking the name resets it."""
    changed = Signal(float)
    STEPS = 200

    def __init__(self, name, low, high, initial):
        super().__init__()
        self.low, self.high, self.initial = low, high, initial
        self.bar = QSlider(Qt.Horizontal)
        self.bar.setRange(0, self.STEPS)
        self.bar.setAccessibleName(name)
        self.bar.setToolTip("Double-click the name to reset")
        self.bar.valueChanged.connect(self._moved)
        self.shown_value = QLabel()
        title = QLabel(name)
        title.mouseDoubleClickEvent = lambda event: self._reset()

        top = QHBoxLayout()
        top.addWidget(title)
        top.addStretch()
        top.addWidget(self.shown_value)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(2)
        layout.addLayout(top)
        layout.addWidget(self.bar)
        self.set_value(initial)

    def value(self):
        return self.low + (self.high - self.low) * self.bar.value() / self.STEPS

    def set_value(self, value):
        """Without reporting a change."""
        with silenced(self.bar):
            self.bar.setValue(round((value - self.low) / (self.high - self.low) * self.STEPS))
        self._show_value()

    def _reset(self):
        self.set_value(self.initial)
        self.changed.emit(self.initial)

    def _moved(self):
        self._show_value()
        self.changed.emit(self.value())

    def _show_value(self):
        self.shown_value.setText(f"{self.value():+.2f}" if self.low < 0 else f"{self.value():.2f}")


class StepPanel(QScrollArea):
    """Base of all steps: a scrolling column of controls, plus what the picture shows and does at this step."""
    title = intro = ""

    def __init__(self, window):
        super().__init__()
        self.window_, self.canvas = window, window.canvas
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        self.column = QVBoxLayout(content)
        self.column.setContentsMargins(18, 16, 18, 16)
        self.column.setSpacing(8)
        self.setWidget(content)
        self.add(label(self.title, "title"), label(self.intro))
        self.build()

    @property
    def project(self):
        return self.window_.project

    # ---- for each step to fill in
    def build(self):
        """Create the controls."""

    def show_step(self, keep_view=False):
        """Bring controls and picture up to date with the project."""

    def leave(self):
        """Another step is about to be shown."""

    def picture_clicked(self, x, y):
        """A click with a "point" tool, in picture pixels."""

    def box_drawn(self, corners):
        """A box drawn with a "box" tool: (4, 2) picture pixels."""

    def shape_drawn(self, points):
        """A polygon or a line drawn by hand: (n, 2) picture pixels."""

    def corner_moved(self, number, x, y):
        """A corner handle was dropped."""

    def picture_dragged(self, dx, dy, finished):
        """The "move" tool is dragging."""

    # ---- laying out controls
    def add(self, *widgets):
        for widget in widgets:
            self.column.addWidget(widget)
        return widgets[0]

    def add_row(self, *widgets):
        row = QHBoxLayout()
        for widget in widgets:
            row.addWidget(widget)
        self.column.addLayout(row)

    def add_form(self, **fields):
        """name=widget; underscores in names become spaces."""
        form = QFormLayout()
        for name, widget in fields.items():
            form.addRow(name.replace("_", " "), widget)
        self.column.addLayout(form)

    def add_stretch(self):
        self.column.addStretch()

    def tool_button(self, text, mode, axes=None, tip="", started=None):
        """Button that switches a drawing tool on and off. mode: name, or function giving it. axes: function giving the directions boxes are aligned to."""
        widget = button(text, tip=tip)
        widget.setObjectName("tool")
        widget.setCheckable(True)

        def toggled(on):
            if on:
                self.window_.switch_off_tools(except_for=widget)
                if started:
                    started()
            self.canvas.set_mode((mode() if callable(mode) else mode) if on else "look", axes() if on and axes else None)

        widget.toggled.connect(toggled)
        self.window_.tool_buttons.append(widget)
        return widget
