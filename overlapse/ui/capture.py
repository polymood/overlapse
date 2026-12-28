"""Window for taking the photos with a connected camera or microscope, including focus stacks."""
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QFile, QPointF, QRectF, QSize, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QShortcut, QTransform
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QHBoxLayout, QListWidget, QListWidgetItem, QMessageBox,
                               QStackedWidget, QVBoxLayout, QWidget)

from ..camera import Camera, find_devices
from ..focus import mark_sharp, merge_focus
from ..guide import CLOSE, FAR, GOOD, LOST, GuideThread
from ..photos import read_photo, save_picture
from ..project import MERGED_FOLDER
from .canvas import Canvas, to_qimage
from .job import Job
from .settings import recall, remember
from .style import ACCENT, MUTED_TEXT
from .style import GOOD as GREEN
from .widgets import button, label, list_box, picture_icon, silenced, size_text

POLL_MS = 15
FRESH = 2                   # pictures to let pass after the click, as those may have been on their way already
PREFIX = "capture-"         # of the file names
LIVE = 0                    # list row of the live picture
ADVICE = {FAR: (ACCENT, "Little overlap, go back a bit"),
          GOOD: (GREEN, "Good spot"),
          CLOSE: (MUTED_TEXT, "Mostly covered, move on"),
          LOST: (ACCENT, "Lost. Go back to a spot you captured")}


class MapView(QWidget):
    """Small map of the photos so far, with the live picture on it."""
    SIZE, RIM = QSize(290, 210), 10

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAccessibleName("Map of the photos so far")
        self.setFixedSize(self.SIZE)
        self.views, self.spot = [], None
        self.hide()

    def show_spot(self, views, spot):
        """views: the photos that have a place. spot: where the live picture is, None if not known yet."""
        self.views, self.spot = views, spot
        self.setVisible(bool(views))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(20, 21, 23, 225))
        colour, advice = ADVICE[self.spot.state] if self.spot else (MUTED_TEXT, "Looking…")
        painter.setPen(QColor(colour))
        text = f"{self.spot.covered:.0%} covered.  {advice}" if self.spot and self.spot.state != LOST else advice
        painter.drawText(QRectF(self.RIM, 4, self.width() - 2 * self.RIM, 22), Qt.AlignVCenter, text)

        shapes = [view.corners for view in self.views]
        if self.spot and self.spot.corners is not None:
            shapes.append(self.spot.corners)
        low, high = np.vstack(shapes).min(0), np.vstack(shapes).max(0)
        space = QRectF(self.RIM, 30, self.width() - 2 * self.RIM, self.height() - 30 - self.RIM)
        zoom = min(space.width() / (high - low)[0], space.height() / (high - low)[1])
        middle = (low + high) / 2
        to_screen = QTransform(zoom, 0, 0, zoom, space.center().x() - middle[0] * zoom, space.center().y() - middle[1] * zoom)
        for view in self.views:
            shrink, m = view.size[0] / view.thumbnail.shape[1], view.place
            painter.setTransform(QTransform(shrink, 0, 0, shrink, 0, 0)
                                 * QTransform(m[0, 0], m[1, 0], m[0, 1], m[1, 1], m[0, 2], m[1, 2]) * to_screen)
            painter.drawImage(0, 0, to_qimage(view.thumbnail[..., ::-1]))
        painter.resetTransform()
        if self.spot and self.spot.corners is not None:
            painter.setPen(QPen(QColor(colour), 2.5))
            painter.drawPolygon(to_screen.map(QPolygonF([QPointF(*corner) for corner in self.spot.corners])))


class CaptureDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window_ = window
        self.camera = self.job = None
        self.shown = 0              # count of the live picture on screen
        self.capture_at = None      # count of the live picture to keep, after a click
        self.captured = []          # files of finished photos
        self.stack = []             # files of the focus stack being taken
        # Continues in the folder of earlier captures. A new one is made with the first capture.
        earlier = [Path(path) for path in window.project.paths]
        self.folder = next((path.parent for path in reversed(earlier) if path.name.startswith(PREFIX)
                            and path.parent.name != MERGED_FOLDER), None)

        self.setWindowTitle("Capture from camera")
        self.resize(1280, 780)
        self._lay_out()
        self.guide = GuideThread(lambda: self.camera.newest if self.camera else (0, None))
        for path, frame in zip(window.project.paths, window.project.frames):
            self.guide.add(path, frame.image)
        self.timer = QTimer(self, interval=POLL_MS)
        self.timer.timeout.connect(self._poll)
        self.timer.start()
        self.finished.connect(self._stop_camera)
        self.find_cameras()

    # ================================================================ controls
    def _lay_out(self):
        self.canvas = Canvas()
        self.canvas.setAccessibleName("Camera picture")
        self.map = MapView(self.canvas)
        self.map.move(12, 12)
        self.message = label("", "empty")
        self.message.setAlignment(Qt.AlignCenter)
        self.middle = QStackedWidget()
        self.middle.addWidget(self.message)
        self.middle.addWidget(self.canvas)

        self.devices = QComboBox()
        self.devices.setAccessibleName("Camera")
        self.devices.currentIndexChanged.connect(self._start_camera)
        self.refresh_button = button("Refresh", self.find_cameras, tip="Look for cameras again")
        self.size_info = label("", "status")
        self.stacking = QCheckBox("Take focus stacks")
        self.stacking.toggled.connect(self._update)
        self.undo_button = button("Undo shot", self.undo_shot, tip="Drop the last shot of this stack")
        self.merge_button = button("Merge stack", self.merge_stack, tip="Make one sharp photo out of the shots")
        self.marking = QCheckBox("Colour what's sharp")
        self.show_map = QCheckBox("Show the map")
        self.show_map.setChecked(recall("map", True))
        self.show_map.toggled.connect(lambda on: remember("map", on))
        self.automatic = QCheckBox("Capture by itself at good spots")
        self.automatic.setToolTip("Takes a photo when the overlap is right and the picture is held still. "
                                  "Take the first photo yourself.")
        self.automatic.toggled.connect(self._update)
        self.capture_button = button("Capture", self.capture, primary=True, tip="Enter")
        self.photo_list = list_box("Captured photos", self._row_changed)
        self.photo_list.setIconSize(QSize(84, 63))
        self.photo_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.photo_list.itemSelectionChanged.connect(self._update)
        self.photo_list.addItem("Live picture")
        self.remove_button = button("Remove selected", self.remove_selected, tip="Moves the files to the trash")
        self.status = label("")
        self.add_button = button("Add to project", self.add_to_project)

        controls = QWidget()
        controls.setFixedWidth(330)
        column = QVBoxLayout(controls)
        column.setContentsMargins(18, 16, 18, 16)
        column.setSpacing(8)

        def add_row(*widgets):
            row = QHBoxLayout()
            for widget in widgets:
                row.addWidget(widget)
            column.addLayout(row)

        column.addWidget(label("Capture", "title"))
        column.addWidget(label("Move the subject between photos. The map tells when the overlap is right. "
                               "Scroll to zoom in, double-click to see everything."))
        column.addWidget(self.devices)
        add_row(self.size_info, self.refresh_button)
        add_row(self.show_map, self.marking)
        column.addWidget(label("Focus stack", "heading"))
        column.addWidget(label("When not everything gets sharp at once: stay on one spot, capture, turn the focus a "
                               "little, capture again. Merge the shots, then move on to the next spot."))
        column.addWidget(self.stacking)
        add_row(self.undo_button, self.merge_button)
        column.addWidget(self.automatic)
        column.addWidget(self.capture_button)
        column.addWidget(self.status)
        column.addWidget(self.photo_list, 1)
        column.addWidget(self.remove_button)
        column.addWidget(self.add_button)
        # Not a default button, as Qt forgets which one that is while it is disabled
        for key in (Qt.Key_Return, Qt.Key_Enter):
            QShortcut(key, self, self.capture_button.click)
        self.canvas.viewport().installEventFilter(self)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.middle, 1)
        layout.addWidget(controls)

    def eventFilter(self, watched, event):
        if event.type() == event.Type.MouseButtonDblClick:
            self.canvas.fit()
            return True
        return super().eventFilter(watched, event)

    def _update(self, *_):
        """Enable what can be done right now."""
        idle, shots = self.job is None and self.capture_at is None, len(self.stack)
        live = self.photo_list.currentRow() <= LIVE
        self.devices.setEnabled(idle and self.devices.count() > 0)
        self.refresh_button.setEnabled(idle)
        self.stacking.setEnabled(idle and not shots)
        self.automatic.setEnabled(not self.stacking.isChecked())
        self.undo_button.setEnabled(idle and shots > 0)
        self.merge_button.setEnabled(idle and shots > 1)
        self.merge_button.setText(f"Merge {shots} shots" if shots > 1 else "Merge stack")
        self.capture_button.setText(f"Capture shot {shots + 1}" if self.stacking.isChecked() else "Capture")
        self.capture_button.setEnabled(idle and live and self.shown > 0 and not self.camera.error)
        self.remove_button.setEnabled(idle and bool(self._selected()))
        self.add_button.setEnabled(idle and not shots and bool(self.captured))
        self.add_button.setToolTip("Merge the focus stack first" if shots else "")

    # ================================================================ camera
    def find_cameras(self):
        devices = find_devices()
        with silenced(self.devices):
            self.devices.clear()
            for device in devices:
                self.devices.addItem(f"{device.name} ({Path(device.path).name})", device)
            names = [device.name for device in devices]
            if recall("camera") in names:
                self.devices.setCurrentIndex(names.index(recall("camera")))
        self._start_camera()

    def _start_camera(self, *_):
        previous, device = self.camera, self.devices.currentData()
        if previous:
            previous.stop()
        self.shown, self.capture_at = 0, None
        self.size_info.setText("")
        self.camera = Camera(device, previous) if device else None
        if device:
            remember("camera", device.name)
        self._show_message("Starting the camera…" if device else "No camera found\n\nPlug one in, then press Refresh")
        self._update()

    def _stop_camera(self, *_):
        self.timer.stop()
        self.guide.stop()
        if self.camera:
            self.camera.stop()
            self.camera.wait(2)

    def _show_message(self, text):
        self.message.setText(text)
        if self.photo_list.currentRow() <= LIVE:
            self.middle.setCurrentWidget(self.message)

    def _poll(self):
        """Show the newest picture, and keep it if it is the one waited for."""
        if not self.camera:
            return
        if self.camera.error:
            if self.message.text() != self.camera.error:
                self.capture_at = None
                self._show_message(self.camera.error)
                self._update()
            return
        count, picture = self.camera.newest
        if count == self.shown:
            return
        first, self.shown = self.shown == 0, count
        if self.photo_list.currentRow() <= LIVE:
            rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
            self.canvas.show_picture(mark_sharp(rgb) if self.marking.isChecked() else rgb, keep_view=True)
            self.middle.setCurrentWidget(self.canvas)
        if first:
            self.size_info.setText(size_text(*picture.shape[1::-1]))
            self._update()
        self._follow()
        if self.capture_at is not None and count >= self.capture_at:
            self.capture_at = None
            self._keep(picture)
            self._update()

    def _follow(self):
        """Show where the live picture is, and capture if that is wanted there."""
        live, spot = self.photo_list.currentRow() <= LIVE and self.show_map.isChecked(), self.guide.spot
        views = [view for view in self.guide.guide.photos.values() if view.place is not None]
        if spot is not self.map.spot or len(views) != len(self.map.views) or live == self.map.isHidden():
            self.map.show_spot(views if live else [], spot)
        if (spot and spot.ready and self.automatic.isChecked() and self.automatic.isEnabled()
                and self.capture_button.isEnabled()):
            self.guide.spot = None              # one photo per spot
            self.capture()

    # ================================================================ capturing
    def capture(self):
        self.capture_at = self.shown + FRESH
        self._update()

    def _keep(self, picture):
        """Write a captured picture to disk at once, so that nothing is lost."""
        now = datetime.now()
        try:
            if self.folder is None:
                pictures = QStandardPaths.writableLocation(QStandardPaths.PicturesLocation) or Path.home()
                self.folder = Path(pictures) / "Overlapse" / f"{now:%Y-%m-%d %H.%M.%S}"
            folder = self.folder
            if self.stacking.isChecked():
                folder = self.stack[0].parent if self.stack else self.folder / f"focus {now:%H.%M.%S}"
            path = folder / _file_name(now)
            save_picture(path, picture)
        except OSError as error:
            QMessageBox.warning(self, "Overlapse", f"Could not save the picture: {error}")
            return
        if self.stacking.isChecked():
            self.stack.append(path)
            self.status.setText(f"{len(self.stack)} in this stack. Turn the focus a little and capture again."
                                if len(self.stack) == 1 else
                                f"{len(self.stack)} in this stack. Merge once every part was sharp in one of them.")
        else:
            self._add_photo(path, picture)
            self.status.setText("Captured. Move on to the next spot.")

    def _add_photo(self, path, picture):
        self.captured.append(path)
        self.guide.add(str(path), picture)
        self.photo_list.addItem(QListWidgetItem(picture_icon(picture), f"{datetime.now():%H:%M:%S}"))
        self.photo_list.item(len(self.captured)).setToolTip(str(path))
        self.photo_list.scrollToBottom()

    def undo_shot(self):
        QFile.moveToTrash(str(self.stack.pop()))
        self.status.setText(f"{len(self.stack)} in this stack.")
        self._update()

    def merge_stack(self):
        shots, target = list(self.stack), self.folder / _file_name(datetime.now())

        def work(report):
            picture = merge_focus(shots, report)
            save_picture(target, picture)
            return picture

        job = self.job = Job(work)
        job.progress.connect(lambda fraction, message: self.status.setText(f"{message} {fraction:.0%}"))
        job.finished.connect(lambda: self._merged(job, target))
        self._update()
        job.start()

    def _merged(self, job, target):
        self.job = None
        if job.error is None:
            self.stack = []
            self._add_photo(target, job.result)
            self.status.setText("Merged. Pick it in the list to check it, or move on to the next spot.")
        else:
            self.status.setText("Not merged. The shots are still there: undo some, or take more.")
            QMessageBox.warning(self, "Overlapse", str(job.error) or type(job.error).__name__)
        self._update()

    # ================================================================ captured photos
    def _selected(self):
        """Numbers of the selected photos. The first row is the live picture."""
        return sorted(index.row() - 1 for index in self.photo_list.selectedIndexes() if index.row() > LIVE)

    def _row_changed(self):
        number = self.photo_list.currentRow() - 1
        if number >= 0:
            try:
                self.canvas.show_picture(read_photo(self.captured[number])[..., ::-1], keep_view=True)
                self.middle.setCurrentWidget(self.canvas)
            except ValueError as error:
                self.status.setText(str(error))
        elif not self.shown or self.camera.error:
            self.middle.setCurrentWidget(self.message)
        self._update()

    def remove_selected(self):
        with silenced(self.photo_list):
            for number in reversed(self._selected()):
                path = str(self.captured.pop(number))
                self.guide.remove(path)
                QFile.moveToTrash(path)
                self.photo_list.takeItem(number + 1)
            self.photo_list.setCurrentRow(LIVE)
        self._row_changed()

    # ================================================================ finishing
    def add_to_project(self):
        if self.window_.photos.add_paths(self.captured):
            self.accept()

    def reject(self):
        """Closed without adding."""
        if self.job:
            self.status.setText("Still merging. Close when it is done.")
            return
        if self.captured or self.stack:
            question = (f"What you captured was not added to the project. The files stay in\n{self.folder}\n\n"
                        "Close anyway?")
            if QMessageBox.question(self, "Overlapse", question) != QMessageBox.Yes:
                return
        super().reject()


def _file_name(time):
    """Sorts in the order taken and never repeats, as photos are matched in the order of their names."""
    return f"{PREFIX}{time:%Y%m%d-%H%M%S}-{time.microsecond // 1000:03d}.png"
