"""The window, driven with mouse and keyboard."""
import time

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
from samples import make_sample

from overlapse.ui.window import CUTOUTS, EXPORT, OUTLINE, PHOTOS, Window


def wait_for(condition, seconds=60):
    until = time.time() + seconds
    while not condition():
        assert time.time() < until, "took too long"
        QApplication.processEvents()
        time.sleep(.005)


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    return sorted(make_sample("map", tmp_path_factory.mktemp("window"))[1].glob("*.jpg"))


@pytest.fixture
def window(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: pytest.fail(a[-1]))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    window = Window()
    window.show()
    yield window
    window.photos.stop_rough_stitch()
    window.colour.settle()
    app.processEvents()


def settle(window):
    wait_for(lambda: window.job is None and not window.record_soon.isActive() and not window.colour.is_busy)


def go(window, photos, step):
    window.project.load(photos)
    window.project.align()
    window.mark_changed()
    settle(window)
    window.go(step)
    settle(window)


def on_screen(window, x, y):
    return window.canvas.mapFromScene(QPointF(x, y))


def test_polygon_with_the_mouse(window, photos):
    go(window, photos[:2], CUTOUTS)
    panel, project, view = window.panel, window.project, window.canvas.viewport()
    panel.cut_tool.click()
    corners = [(300, 200), (900, 220), (880, 700), (320, 650)]
    for corner in corners[:3] + [(10, 10)]:
        QTest.mouseClick(view, Qt.LeftButton, pos=on_screen(window, *corner))
    QTest.keyClick(window.canvas, Qt.Key_Backspace)                 # the last one was a mistake
    middle = on_screen(window, 600, 400)
    QTest.mousePress(view, Qt.LeftButton, pos=middle)               # dragging only moves the picture
    QTest.mouseMove(view, middle + QPoint(30, 20))
    QTest.mouseRelease(view, Qt.LeftButton, pos=middle + QPoint(30, 20))
    QTest.mouseClick(view, Qt.LeftButton, pos=on_screen(window, *corners[3]))
    QTest.mouseClick(view, Qt.LeftButton, pos=on_screen(window, *corners[0]))       # closes it
    assert len(project.cuts) == 1 and project.cuts[0].keep
    pixel = 1.5 / window.canvas.transform().m11()
    assert np.allclose(project.cuts[0].points, corners, atol=pixel)
    assert not panel.cut_tool.isChecked() and window.canvas.mode == "look"
    assert project.preview[400, 600, 3] == 255 and project.preview[100, 100, 3] == 0

    window.canvas.corner_moved.emit(0, 50.0, 60.0)                  # a handle was dragged
    assert project.cuts[0].points[0] == [50.0, 60.0]
    panel.flip_button.click()
    assert project.preview[400, 600, 3] == 0 and project.preview[20, 20, 3] == 255
    panel.remove_cut_button.click()
    assert not project.cuts and project.preview[400, 600, 3] == 255


@pytest.mark.parametrize("shape, kind", [("Ellipse or circle", "ellipse"), ("Rectangle", "rectangle"), ("Drawn by hand", "polygon")])
def test_shapes_by_dragging(window, photos, shape, kind):
    go(window, photos[:2], CUTOUTS)
    panel, project, view = window.panel, window.project, window.canvas.viewport()
    panel.shape.setCurrentText(shape)
    panel.action.setCurrentIndex(1)
    panel.cut_tool.click()
    path = [(300, 300), (700, 310), (690, 650), (310, 640)] if kind == "polygon" else [(300, 300), (700, 600)]
    QTest.mousePress(view, Qt.LeftButton, pos=on_screen(window, *path[0]))
    for spot in path[1:]:
        QTest.mouseMove(view, on_screen(window, *spot))
    QTest.mouseRelease(view, Qt.LeftButton, pos=on_screen(window, *path[-1]))
    assert [(cut.kind, cut.keep) for cut in project.cuts] == [(kind, False)]
    assert project.preview[450, 500, 3] == 0 and project.preview[100, 100, 3] == 255
    corner = project.preview[308, 308, 3]
    assert corner == (255 if kind == "ellipse" else 0)
    window.grab()                                                   # everything can be painted


def test_undo_and_redo(window, photos):
    go(window, photos[:2], OUTLINE)
    project = window.project
    assert not window.undo_action.isEnabled()                       # aligning cannot be undone
    before = np.array(project.outline.corners)
    window.canvas.corner_moved.emit(0, 80.0, 70.0)
    settle(window)
    moved = np.array(project.outline.corners)
    window.go(CUTOUTS)
    settle(window)
    size = project.preview.shape
    project.add_cut("rectangle", True, [[100, 100], [500, 100], [500, 500], [100, 500]])
    window.panel._holes_changed()
    settle(window)
    window.go(4)
    for value in (.2, .4, .6):                                      # one drag of a slider
        window.colour.sliders["exposure"].changed.emit(value)
    settle(window)
    brighter = project.preview.copy()

    window.undo_action.trigger()
    assert project.tone.exposure == 0 and len(project.cuts) == 1
    assert project.preview[300, 300, :3].sum() < brighter[300, 300, :3].sum()
    window.undo_action.trigger()
    assert not project.cuts and np.allclose(project.outline.corners, moved)
    window.undo_action.trigger()
    settle(window)                                                  # builds the picture for the old outline
    assert np.allclose(project.outline.corners, before) and project.preview.shape != size
    assert not window.undo_action.isEnabled()
    for _ in range(3):
        window.redo_action.trigger()
        settle(window)
    assert project.tone.exposure == .6 and len(project.cuts) == 1 and np.allclose(project.outline.corners, moved)
    assert np.abs(project.preview.astype(int) - brighter).max() <= 1
    assert not window.redo_action.isEnabled()


def test_cancelled_work_keeps_the_history(window, photos):
    go(window, photos[:2], OUTLINE)
    window.canvas.corner_moved.emit(0, 80.0, 70.0)
    settle(window)
    window.go(CUTOUTS)
    window.cancel()
    settle(window)
    assert window.undo_action.isEnabled()


def test_one_photo_from_start_to_export(window, photos, tmp_path, monkeypatch):
    window.photos.add_paths([photos[0]])
    settle(window)
    assert window.photos.align_button.isEnabled()
    window.photos.align()
    settle(window)
    assert window.step == OUTLINE
    window.go(EXPORT)
    settle(window)
    window.panel.folder.setText(str(tmp_path / "out"))
    window.panel._set("folder", str(tmp_path / "out"))
    window.panel.checks["solid"].setChecked(False)
    window.panel.checks["small"].setChecked(False)
    window.panel.export()
    settle(window)
    files = list((tmp_path / "out").iterdir())
    assert len(files) == 1 and cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED).shape[2] == 4
    window.panel.copy()
    settle(window)
    assert not QApplication.clipboard().image().isNull()

    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Discard)
    window.new_project()                                            # keeps the choice of files, not the name
    options = window.project.export_options
    assert window.step == PHOTOS and (options.solid, options.small, options.transparent) == (False, False, True)
    assert options.folder == "" and options.name == "stitched"
    assert not window.undo_action.isEnabled()


def test_recent_projects(window, photos, tmp_path):
    from overlapse.ui.settings import recent_projects
    go(window, photos[:2], OUTLINE)
    window.project_path = str(tmp_path / "a.overlapse")
    assert window.save() and recent_projects() == [window.project_path]
    window.new_project()
    window.open(recent_projects()[0])
    settle(window)
    assert window.step == OUTLINE and len(window.project.frames) == 2


def test_merging_focus_of_added_photos(window, photos, tmp_path):
    sharp = cv2.imread(str(photos[0]))
    blurred, half = cv2.GaussianBlur(sharp, (0, 0), 4), sharp.shape[1] // 2
    left, right = np.hstack([sharp[:, :half], blurred[:, half:]]), np.hstack([blurred[:, :half], sharp[:, half:]])
    for name, picture in (("1a", left), ("1b", right), ("2", cv2.imread(str(photos[1])))):
        cv2.imwrite(str(tmp_path / f"{name}.png"), picture)
    window.photos.add_paths([tmp_path])
    settle(window)
    for row in (1, 2):
        window.photos.photo_list.item(row).setSelected(True)
    window.photos.photo_list.item(0).setSelected(False)
    window.photos.merge_focus()
    settle(window)
    names = [path.rsplit("/", 1)[1] for path in window.project.paths]
    assert names == ["1a-merged.png", "2.png"] and (tmp_path / "1b.png").exists()
    merged = cv2.imread(window.project.paths[0])
    assert cv2.absdiff(merged, sharp).mean() < .5 * cv2.absdiff(left, sharp).mean()


def test_going_back_and_forth_between_outline_and_picture(window, photos):
    go(window, photos[:2], CUTOUTS)
    for everything in (True, False, True, False):
        window.go(OUTLINE)
        window.panel.crop(everything=everything)
        settle(window)
        window.go(CUTOUTS)
        settle(window)
        assert window.step == CUTOUTS
    while window.undo_action.isEnabled():
        window.undo_action.trigger()
        settle(window)
        assert window.step == CUTOUTS and window.project.preview is not None


def test_cancelling_what_undo_started(window, photos):
    go(window, photos[:2], OUTLINE)
    window.canvas.corner_moved.emit(0, 80.0, 70.0)
    settle(window)
    window.go(CUTOUTS)
    settle(window)
    window.undo_action.trigger()
    window.cancel()
    settle(window)
    assert window.step == (OUTLINE if window.project.picture is None else CUTOUTS)
    window.go(CUTOUTS)
    settle(window)
    assert window.step == CUTOUTS


def test_changes_outside_the_history_keep_redo(window, photos):
    go(window, photos[:2], OUTLINE)
    window.canvas.corner_moved.emit(0, 80.0, 70.0)
    settle(window)
    window.undo_action.trigger()
    window.mark_changed()                   # as after an export
    settle(window)
    assert window.redo_action.isEnabled()


def test_an_ellipse_cannot_be_folded(window, photos):
    go(window, photos[:2], CUTOUTS)
    square = [[100.0, 100.0], [500.0, 100.0], [500.0, 500.0], [100.0, 500.0]]
    window.project.add_cut("ellipse", True, square)
    window.panel._list_cuts()
    window.panel.cut_list.setCurrentRow(0)
    window.canvas.corner_moved.emit(0, 450.0, 450.0)
    assert window.project.cuts[0].points == square
