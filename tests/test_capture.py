"""The capture window with a pretend camera, up to photos in the project."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time

import cv2
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton
from samples import make_sample, town_map

from overlapse.camera import Device
from overlapse.ui import capture
from overlapse.ui.window import EXPORT, PHOTOS, Window


class PretendCamera:
    picture = None

    def __init__(self, device, previous=None):
        self.error, self.count = "", 0

    @property
    def newest(self):
        self.count += 1
        return self.count, self.picture

    def stop(self):
        pass

    def wait(self, seconds=None):
        pass


def wait_for(condition, seconds=60):
    until = time.time() + seconds
    while not condition():
        assert time.time() < until, "took too long"
        QApplication.processEvents()
        time.sleep(.005)


@pytest.fixture
def dialog(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(capture, "Camera", PretendCamera)
    monkeypatch.setattr(capture, "find_devices", lambda: [Device("/dev/video0", "Pretend")])
    monkeypatch.setattr(capture.QFile, "moveToTrash", os.remove)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: pytest.fail(a[-1]))
    PretendCamera.picture = cv2.GaussianBlur(cv2.randu(cv2.UMat(480, 640, cv2.CV_8UC3).get(), 0, 255), (0, 0), 3)
    window = Window()
    dialog = capture.CaptureDialog(window)
    dialog.folder = tmp_path / "session"
    dialog.show()
    wait_for(dialog.capture_button.isEnabled)
    yield dialog
    dialog.timer.stop()
    dialog.guide.stop()
    window.photos.stop_rough_stitch()
    app.processEvents()


def take(dialog, picture):
    PretendCamera.picture = picture
    dialog.capture_button.click()
    wait_for(dialog.capture_button.isEnabled)


def test_captured_photos_can_be_stitched(dialog, tmp_path):
    _, folder = make_sample("map", tmp_path)
    tiles = [cv2.imread(str(path)) for path in sorted(folder.glob("*.jpg"))[:4]]
    take(dialog, tiles[0])
    for tile in tiles[1:]:
        take(dialog, tile)
    paths = [str(path) for path in dialog.captured]
    dialog.add_button.click()
    window = dialog.window_
    wait_for(lambda: window.job is None)
    assert not dialog.isVisible()
    assert window.project.paths == paths                # in the order taken
    window.photos.stop_rough_stitch()
    window.project.align()
    assert len(window.project.placed) == 4


def test_focus_stack_becomes_one_photo(dialog):
    sharp = PretendCamera.picture
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3)
    left, right = blurred.copy(), blurred.copy()
    left[:, :320], right[:, 320:] = sharp[:, :320], sharp[:, 320:]
    dialog.stacking.setChecked(True)
    for picture in (left, right, right):
        take(dialog, picture)
    dialog.undo_button.click()
    assert len(dialog.stack) == 2 and not dialog.captured and not dialog.stacking.isEnabled()
    dialog.merge_button.click()
    wait_for(lambda: dialog.job is None)
    assert not dialog.stack and len(dialog.captured) == 1
    merged = cv2.imread(str(dialog.captured[0]))
    assert cv2.absdiff(merged, sharp).mean() < .5 * cv2.absdiff(left, sharp).mean()


def test_closing_asks_before_leaving_photos_behind(dialog, monkeypatch):
    take(dialog, PretendCamera.picture)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.No)
    dialog.close()
    assert dialog.isVisible()
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    dialog.close()
    assert not dialog.isVisible() and dialog.captured[0].exists()


def test_removing_a_photo(dialog):
    for _ in range(2):
        take(dialog, PretendCamera.picture)
    first, second = dialog.captured
    dialog.photo_list.setCurrentRow(1)
    assert not dialog.capture_button.isEnabled()        # looking at a photo, not at the live picture
    dialog.remove_button.click()
    assert dialog.captured == [second] and not first.exists()
    assert dialog.capture_button.isEnabled()


def test_enter_captures_again_and_again(dialog):
    for count in (1, 2, 3):
        QTest.keyClick(dialog.focusWidget() or dialog, Qt.Key_Return)
        wait_for(lambda: len(dialog.captured) == count, 5)
        wait_for(dialog.capture_button.isEnabled)


def test_continue_or_new_project_after_export(dialog, tmp_path, monkeypatch):
    window, project = dialog.window_, dialog.window_.project
    _, folder = make_sample("map", tmp_path)
    for path in sorted(folder.glob("*.jpg"))[:3]:
        take(dialog, cv2.imread(str(path)))
    third = dialog.captured.pop()
    dialog.add_button.click()
    wait_for(lambda: window.job is None)
    window.photos.stop_rough_stitch()
    project.align()
    project.export_options.name, window.project_path = "board", "old.overlapse"
    window.go(EXPORT)
    wait_for(lambda: window.job is None)
    buttons = {b.text(): b for b in window.panels[EXPORT].findChildren(QPushButton)}

    def answer(choice):
        asked = []
        monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a[2]) or choice)
        return asked

    buttons["Continue with this project"].click()
    assert window.step == PHOTOS and window.project is project and len(project.paths) == 2 and project.is_aligned
    assert capture.CaptureDialog(window).folder == dialog.folder        # more captures go to the same place

    window.go(EXPORT)
    asked = answer(QMessageBox.Cancel)
    buttons["New project"].click()
    assert asked == ["Save this project first?"] and window.step == EXPORT and window.project is project

    answer(QMessageBox.Discard)
    buttons["New project"].click()
    assert window.step == PHOTOS and not window.project.paths and window.project_path is None
    assert window.middle.currentIndex() == 0 and window.photos.photo_list.count() == 1      # the empty page
    assert not window.step_buttons[EXPORT].isEnabled() and window.windowTitle() == "Overlapse"

    window.photos.add_paths([third, dialog.captured[0]])                # and it can be filled again
    wait_for(lambda: window.job is None)
    assert len(window.project.paths) == 2 and not window.project.is_aligned


def test_new_project_can_save_the_old_one(dialog, tmp_path, monkeypatch):
    window = dialog.window_
    _, folder = make_sample("map", tmp_path)
    window.project.load(sorted(folder.glob("*.jpg"))[:2])
    window.project.align()
    window.mark_changed()
    window.project_path = str(tmp_path / "old.overlapse")
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Save)
    window.new_project()
    assert (tmp_path / "old.overlapse").exists() and not window.project.paths


def test_captures_by_itself_at_good_spots(dialog):
    subject = town_map()

    def look_at(x, y, seconds=1.2):
        PretendCamera.picture = subject[y:y + 720, x:x + 1280].copy()
        until = time.time() + seconds
        wait_for(lambda: time.time() > until)

    look_at(200, 300, .1)
    dialog.capture_button.click()
    wait_for(lambda: len(dialog.captured) == 1)
    dialog.automatic.setChecked(True)
    look_at(200, 300)
    look_at(400, 300)
    assert len(dialog.captured) == 1 and dialog.guide.spot.state == "close"     # hardly anything new to see
    look_at(950, 300)
    assert len(dialog.captured) == 2                                            # once, although it stays there
    assert dialog.guide.spot.covered > .95 and dialog.map.isVisible()
    look_at(2300, 1600)
    assert len(dialog.captured) == 2 and dialog.guide.spot.state == "lost"
    dialog.grab()
    dialog.photo_list.setCurrentRow(2)
    dialog.remove_button.click()
    look_at(950, 300)
    assert len(dialog.captured) == 2                                            # its place is free again
