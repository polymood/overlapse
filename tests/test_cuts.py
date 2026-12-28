"""Cuts, holes and boxes: exact at any size, on the same spot after the frame changed, and kept in project files."""
import json

import cv2
import numpy as np
import pytest
from samples import make_sample

from overlapse.project import Project
from overlapse.project_file import open_project, save_project
from overlapse.rendering.cutouts import Cut, alpha_tile, kept_area

SQUARE = [[20, 20], [80, 20], [80, 80], [20, 80]]


def test_shapes_have_the_right_area():
    areas = [("rectangle", SQUARE, 3600), ("ellipse", SQUARE, np.pi * 900), ("polygon", [[20, 20], [80, 20], [20, 80]], 1800)]
    for kind, points, area in areas:
        for scale in (1, 3):
            kept, removed = (alpha_tile(None, (), 0, 0, 100 * scale, 100 * scale, scale, [Cut(kind, keep, points)])
                             for keep in (True, False))
            assert kept.sum() == pytest.approx(area * scale ** 2, rel=.02)
            assert np.allclose(kept + removed, 1)


def test_keep_and_remove_together():
    cuts = [Cut("rectangle", True, SQUARE), Cut("rectangle", False, [[40, 40], [60, 40], [60, 60], [40, 60]]),
            Cut("rectangle", True, [[0, 0], [10, 0], [10, 10], [0, 10]])]
    alpha = alpha_tile(None, [(30, 30, 5)], 0, 0, 100, 100, 1, cuts)
    assert [alpha[at] for at in ((5, 5), (15, 15), (25, 70), (50, 50), (30, 30))] == [1, 0, 1, 0, 0]
    assert kept_area(cuts, 100, 100, 1) == (0, 0, 80, 80)
    assert kept_area([], 100, 90, 1) == (0, 0, 100, 90)


def test_tiles_join_without_a_trace():
    cuts = [Cut("ellipse", True, [[5.3, 9.1], [88, 3], [97, 71], [2, 90]]),
            Cut("polygon", False, [[30, 30], [61.7, 35], [45, 66.6]])]
    whole = alpha_tile(None, (), 0, 0, 300, 300, 3, cuts)
    tiles = np.vstack([np.hstack([alpha_tile(None, (), x, y, w, h, 3, cuts) for x, w in ((0, 130), (130, 170))])
                       for y, h in ((0, 77), (77, 223))])
    assert np.allclose(whole, tiles, atol=1e-5)


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    return sorted(make_sample("map", tmp_path_factory.mktemp("cuts"))[1].glob("*.jpg"))


@pytest.fixture
def project(photos):
    project = Project()
    project.load(photos[:2])
    project.align()
    project.build()
    return project


def under(project, x, y):
    """The place in the draft that a spot of the result shows."""
    outline, (height, width) = project.picture.plan.outline, project.preview.shape[:2]
    return project.draft.to_pixels(outline.world(np.array([x / width]), np.array([y / height])))[0]


def test_marks_stay_on_the_subject(project):
    height, width = project.preview.shape[:2]
    project.holes = [(width * .4, height * .4, 20.0)]
    project.keep_whole = [(.45, .55, .45, .55)]
    assert project.add_cut("rectangle", False, [[width * .6, 300], [width * .7, 300], [width * .7, 400], [width * .6, 400]])
    assert not project.add_cut("polygon", True, [[1, 1], [2, 1], [1, 2]])           # as good as nothing
    hole, corner = under(project, *project.holes[0][:2]), under(project, *project.cuts[0].points[0])
    corners = project.draft.to_pixels(project.outline.corners)
    project.move_corner(0, corners[0] + [60, 40])
    project.move_corner(2, corners[2] - [50, 30])
    project.turn_result()
    project.build()
    assert project.preview.shape[0] > project.preview.shape[1]                      # was turned
    assert np.allclose(under(project, *project.holes[0][:2]), hole, atol=1)
    assert np.allclose(under(project, *project.cuts[0].points[0]), corner, atol=1)
    assert len(project.keep_whole) == 1


def test_export_is_only_as_large_as_what_is_kept(project, tmp_path):
    project.add_cut("ellipse", True, [[100, 200], [500, 200], [500, 450], [100, 450]])
    assert project.result_size() == (400, 250)
    project.export_options.folder, project.export_options.small = str(tmp_path), False
    files = {path.suffix: cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in project.export()}
    picture = files[".png"]
    assert picture.shape == (250, 400, 4)
    assert picture[0, 0, 3] == 0 and picture[125, 200, 3] == 255 and picture[125, 2, 3] == 255
    preview = project.preview[200:450, 100:500, 2::-1].astype(int)
    solid = cv2.erode(picture[..., 3], np.ones((9, 9))) == 255
    assert np.abs(picture[..., :3] - preview)[solid].mean() < 6


def test_project_files(project, photos, tmp_path):
    project.add_cut("polygon", True, [[100, 100], [400, 120], [300, 500]])
    path = tmp_path / "test.overlapse"
    save_project(project, path)
    again = Project()
    open_project(again, path)
    again.build()
    assert again.cuts[0].keep and np.allclose(again.cuts[0].points, project.cuts[0].points, atol=.01)
    data = json.loads(path.read_text())
    del data["cuts"], data["marks_outline"]                     # as written before there were cuts
    path.write_text(json.dumps(data))
    open_project(again, path)
    again.build()
    assert again.cuts == []


def test_a_single_photo(photos, tmp_path):
    project = Project()
    project.load(photos[:1])
    project.rough_stitch()
    project.align()
    project.crop(everything=True)
    project.build()
    photo = cv2.imread(str(photos[0]))
    height, width = project.preview.shape[:2]
    if width < height:
        project.turn_result()
        project.build()
    assert np.allclose(sorted(project.result_size()), sorted(photo.shape[:2]), atol=12)
    project.export_options.folder = str(tmp_path)
    assert all(path.exists() for path in project.export())
