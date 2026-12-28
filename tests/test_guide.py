"""Following a live picture over a known subject."""
import cv2
import numpy as np
import pytest
from samples import hills, town_map

from overlapse.guide import CLOSE, FAR, GOOD, LOST, STILL_LOOKS, Guide

WIDTH, HEIGHT = 1280, 720


@pytest.fixture(scope="module")
def subject():
    return town_map()


def part(subject, x, y):
    return subject[y:y + HEIGHT, x:x + WIDTH]


def test_overlap_is_measured(subject):
    guide = Guide()
    guide.add("a", part(subject, 300, 300))
    guide.add("b", part(subject, 1100, 300))
    for x, y, state in ((400, 340, CLOSE), (700, 800, GOOD), (1900, 300, GOOD), (900, 890, FAR)):
        mask = np.zeros(subject.shape[:2], bool)
        mask[300:300 + HEIGHT, 300:1100 + WIDTH] = True
        spot = guide.follow(part(subject, x, y))
        assert spot.covered == pytest.approx(part(mask, x, y).mean(), abs=.03)
        assert spot.state == state
        assert np.allclose(spot.corners[0], [x - 300, y - 300], atol=4)


def test_unknown_places_are_admitted(subject):
    guide = Guide()
    guide.add("a", part(subject, 0, 0))
    for picture in (part(subject, 2300, 1600), hills()[:HEIGHT, :WIDTH], np.full((HEIGHT, WIDTH, 3), 128, np.uint8)):
        assert guide.follow(picture).state == LOST


def test_ready_only_when_still_and_sharp(subject):
    guide = Guide()
    guide.add("a", part(subject, 300, 300))
    there = part(subject, 1000, 300)
    assert not any(guide.follow(part(subject, 960 + 10 * k, 300)).ready for k in range(6))      # moving
    assert [guide.follow(there).ready for _ in range(STILL_LOOKS + 1)][-1]
    assert not any(guide.follow(cv2.GaussianBlur(there, (0, 0), 6)).ready for _ in range(STILL_LOOKS + 1))
