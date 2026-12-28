"""Step 1: adding, turning and removing photos, with a rough stitch as preview."""
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QFileDialog, QListWidget, QListWidgetItem, QMessageBox

from ...photos import PICTURE_TYPES, find_photos
from ..capture import CaptureDialog
from ..job import Cancelled, Job
from ..style import DARK_RGB
from ..widgets import Slider, StepPanel, button, choice, label, list_box, picture_icon, silenced, size_text

KINDS = {"auto": "Work out what it is",
         "flat": "Flat thing, camera moved along",
         "scenery": "Scenery, camera turned on the spot"}
BACKGROUND_TINT = np.array([255, 110, 60])


class PhotosStep(StepPanel):
    title = "Photos"
    intro = "Neighbouring photos should share a third to a half. A rough stitch appears here as soon as they are read."

    def build(self):
        self.rough = None               # (picture, photo outlines, photo numbers)
        self.rough_job = None

        self.add_row(button("Add photos…", self.choose_photos), button("Add folder…", self.choose_folder))
        self.add(button("Capture from camera…", self.capture, tip="Take the photos with a USB camera, microscope or "
                                                                  "HDMI capture card"))
        self.photo_list = self.add(list_box("Photos", self.show_selected))
        self.photo_list.setIconSize(QSize(84, 63))
        self.photo_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.photo_list.setMinimumHeight(260)
        self.photo_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.add_row(button("Rotate left", lambda: self.window_.rotate(-1), tip="Selected photos, or all of them (Ctrl+[)"),
                     button("Rotate right", lambda: self.window_.rotate(1), tip="Selected photos, or all of them (Ctrl+])"))
        self.add_row(button("Remove selected", self.remove_selected),
                     button("Merge focus", self.merge_focus, tip="Select shots of one spot that are sharp in different "
                                                                 "places. They become one that is sharp all over."))
        self.kind = self.add(choice("What was photographed", list(KINDS.values()), self._kind_chosen))

        self.add(label("Background", "heading"),
                 label("Tinted parts, such as the table, are ignored when matching. Pick a photo to see them; "
                       "click the table if the tint is wrong."))
        self.background_tool = self.tool_button("Click the background", "point")
        self.add_row(self.background_tool, button("Clear", self.clear_background, tip="Use every part of the photos"))
        self.tolerance = self.add(Slider("Colour range", .4, 2.5, 1.0))
        self.tolerance.changed.connect(self._tolerance_changed)
        self.add_stretch()
        self.align_button = self.add(button("Align photos", self.align, primary=True))

    # ================================================================ adding and removing
    def choose_photos(self):
        types = " ".join(f"*{t} *{t.upper()}" for t in sorted(PICTURE_TYPES | {".zip"}))
        paths, _ = QFileDialog.getOpenFileNames(self, "Add photos", self.window_.usual_folder(),
                                                f"Photos and ZIPs ({types})")
        if paths:
            self.add_paths(paths)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Add folder", self.window_.usual_folder())
        if folder:
            self.add_paths([folder])

    def capture(self):
        dialog = CaptureDialog(self.window_)
        dialog.exec()
        dialog.deleteLater()

    def add_paths(self, paths):
        """Returns whether it went ahead."""
        if not self.window_.may_start_over("Adding photos"):
            return False
        project, source = self.project, Path(paths[0])
        folder = source if source.is_dir() else source.parent
        same_folder = folder in {Path(path).parent for path in project.paths}

        def load(report):
            everything = project.paths + [str(path) for path in find_photos(paths)]
            project.load(sorted(everything, key=lambda path: Path(path).name), report)
            if not same_folder:                 # otherwise keep the name and folder, which may have been changed
                project.export_options.name = folder.name or "stitched"
                project.export_options.folder = str(folder.parent / "overlapse-output")

        self.window_.step = 0
        self.window_.run(load, self._loaded, "Reading photos")
        return True

    def remove_selected(self):
        selected = set(self.selected_photos())
        if not selected or not self.window_.may_start_over("Removing photos"):
            return
        left = [path for number, path in enumerate(self.project.paths) if number not in selected]
        if not left:
            QMessageBox.information(self, "Overlapse", "One photo has to stay. File, New project starts from scratch.")
            return
        self.window_.run(lambda report: self.project.load(left, report), self._loaded, "Reading photos")

    def merge_focus(self):
        numbers = self.selected_photos()
        if len(numbers) < 2:
            self.window_.set_status("Select two or more shots of the same spot first (Ctrl or Shift and click).")
        elif self.window_.may_start_over("Merging photos"):
            self.window_.run(lambda report: self.project.merge_focus(numbers, report), self._loaded, "Merging")

    def forget(self):
        """The project was replaced by an empty one."""
        self.stop_rough_stitch()
        self.rough = None
        self.photo_list.setCurrentRow(0)

    def _loaded(self, _=None):
        self.photo_list.setCurrentRow(0)
        self.window_.refresh()
        self.start_rough_stitch()

    def turn_photos(self, quarter_turns):
        if not self.window_.may_start_over("Turning photos"):
            return
        self.stop_rough_stitch()
        self.project.turn_photos(self.selected_photos() or range(len(self.project.frames)), quarter_turns)
        self.window_.mark_changed()
        self.window_.refresh()
        self.start_rough_stitch()

    def selected_photos(self):
        """Numbers of the selected photos. The first row is the rough stitch."""
        return sorted(index.row() - 1 for index in self.photo_list.selectedIndexes() if index.row() > 0)

    # ================================================================ settings
    def _kind_chosen(self, index):
        self.project.kind = list(KINDS)[index]
        self.window_.mark_changed()
        self.start_rough_stitch()

    def clear_background(self):
        self.project.clear_background()
        self._background_changed()

    def picture_clicked(self, x, y):
        self.project.add_background_at(max(self.photo_list.currentRow() - 1, 0), x, y)
        self._background_changed()

    def _tolerance_changed(self, value):
        self.project.background_tolerance = value
        self._background_changed()

    def _background_changed(self):
        self.window_.mark_changed()
        self.show_selected(keep_view=True)

    def align(self):
        project, window = self.project, self.window_
        if not window.may_start_over("Aligning again"):
            return

        def done(_):
            if len(project.placed) < len(project.frames) or any(map(window.joins.is_doubtful, project.joins_in_use)):
                window.show_step(1)
                window.set_status("Some joins need a look before you go on.")
            else:
                window.show_step(2)
                window.set_status(f"All {len(project.placed)} photos placed. Check the outline.")

        window.run(project.align, done, "Aligning")

    # ================================================================ rough stitch
    def start_rough_stitch(self):
        self.stop_rough_stitch()
        if len(self.project.frames) < 2 or self.window_.job:
            return
        self.rough = None
        job = self.rough_job = Job(self.project.rough_stitch)
        job.finished.connect(lambda: self._rough_stitch_done(job))
        job.progress.connect(lambda fraction, message: self._rough_stitch_progress(job, fraction, message))
        job.start()
        if self.window_.step == 0:
            self.show_selected()

    def stop_rough_stitch(self):
        job, self.rough_job = self.rough_job, None
        if job:
            job.cancel()
            job.wait()

    def _rough_stitch_progress(self, job, fraction, message):
        if job is self.rough_job:
            self.window_.set_status(f"{message} {fraction:.0%}")

    def _rough_stitch_done(self, job):
        if job is not self.rough_job:           # replaced or stopped meanwhile
            return
        self.rough_job = None
        if job.error is None:
            self.rough = job.result
            used, total = len(job.result[2]), len(self.project.frames)
            self.window_.set_status(
                f"Rough stitch of all {total} photos" if used == total else
                f"Rough stitch uses {used} of {total} photos. Align photos looks harder for the rest.")
        elif not isinstance(job.error, Cancelled):
            self.window_.set_status(str(job.error))
        if self.window_.step == 0 and self.photo_list.currentRow() <= 0 and not self.window_.job:
            self.show_selected()

    # ================================================================ showing
    def show_step(self, keep_view=False):
        project, row = self.project, max(self.photo_list.currentRow(), 0)
        with silenced(self.photo_list, self.kind):
            self.photo_list.clear()
            self.photo_list.addItem("Rough stitch")
            for number, frame in enumerate(project.frames):
                self.photo_list.addItem(self._list_item(number, frame))
            self.photo_list.setCurrentRow(min(row, len(project.frames)))
            self.kind.setCurrentIndex(list(KINDS).index(project.kind))
        self.tolerance.set_value(project.background_tolerance)
        self.align_button.setEnabled(bool(project.frames))
        self.align_button.setText("Use this photo" if len(project.frames) == 1 else "Align photos")
        self.show_selected()

    @staticmethod
    def _list_item(number, frame):
        photo = frame.photo
        item = QListWidgetItem(picture_icon(frame.image), f"{number + 1}   {Path(photo.path).name}")
        lens = f"{photo.focal_35mm:.0f} mm equivalent" if photo.focal_35mm else "lens unknown"
        item.setToolTip(f"{photo.width} x {photo.height}, {lens}")
        return item

    def show_selected(self, keep_view=False):
        number = self.photo_list.currentRow() - 1
        if not self.project.frames or number >= len(self.project.frames):
            return
        if len(self.project.frames) == 1:
            number = 0
        self.background_tool.setEnabled(number >= 0)
        if number >= 0:
            self._show_photo(number, keep_view)
        else:
            self._show_all(keep_view)

    def _show_photo(self, number, keep_view):
        frame = self.project.frames[number]
        image, background = frame.image[..., ::-1].copy(), self.project.background_in(number)
        image[background] = (image[background] * .45 + BACKGROUND_TINT * .3).astype(np.uint8)
        self.canvas.show_picture(image, keep_view)
        self.canvas.set_overlay()
        self.window_.set_size_info(size_text(frame.photo.width, frame.photo.height))

    def _show_all(self, keep_view):
        photos = [frame.photo for frame in self.project.frames]
        megapixels = sum(photo.width * photo.height for photo in photos) / 1e6
        self.window_.set_size_info(f"{len(photos)} photos, {megapixels:.0f} MP in all")
        if self.rough is None:
            self.canvas.show_picture(self._contact_sheet(), keep_view)
            self.canvas.set_overlay()
            if self.rough_job:
                self.window_.set_status("Making a rough stitch…")
            return
        image, footprints, numbers = self.rough
        selected = self.selected_photos()
        frames = [(points, str(numbers[k] + 1)) for points, k in footprints if not selected or numbers[k] in selected]
        self.canvas.show_picture(image[..., ::-1], keep_view)
        self.canvas.set_overlay(frames=frames)

    def _contact_sheet(self, cell_width=250, cell_height=190, gap=10):
        """All photos side by side, until the rough stitch is there."""
        frames = self.project.frames
        columns = int(np.ceil(np.sqrt(len(frames) * 1.4)))
        rows = int(np.ceil(len(frames) / columns))
        sheet = np.full((rows * cell_height, columns * cell_width, 3), DARK_RGB, np.uint8)
        for number, frame in enumerate(frames):
            height, width = frame.image.shape[:2]
            scale = min((cell_width - gap) / width, (cell_height - gap) / height)
            small = cv2.resize(frame.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[..., ::-1]
            height, width = small.shape[:2]
            top = number // columns * cell_height + (cell_height - height) // 2
            left = number % columns * cell_width + (cell_width - width) // 2
            sheet[top:top + height, left:left + width] = small
        return sheet
