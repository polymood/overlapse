"""Follows the live picture while photos are taken: where it is among the photos so far, and how much it overlaps."""
import threading
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

LOOK_AT = 640               # px, width at which pictures are compared
DETAILS = 700               # per picture
DISTINCT = .8               # best match at most this much of the second best
ENOUGH = 15                 # agreeing details that make a place certain
ALIKE = .65                 # correlation of the shared part; less is a repeated detail somewhere else
MOST_ZOOM = 1.6             # larger changes of size are false matches
PLENTY, LITTLE = .6, .22    # share of the live picture that is already covered
STILL = .004                # of the width, movement between two looks
STILL_LOOKS = 4
SHARP_ENOUGH = .5           # of the detail in the photo next to it
PAUSE = .06                 # seconds between two looks
FAR, GOOD, CLOSE, LOST = "far", "good", "close", "lost"


@dataclass
class View:
    """A picture, by its details."""
    size: tuple
    points: np.ndarray          # in pixels of the whole picture
    descriptors: np.ndarray
    detail: float               # how sharp it is
    thumbnail: np.ndarray       # BGR
    place: np.ndarray = None    # 2x3, its pixels -> the map

    @property
    def corners(self):
        width, height = self.size
        return np.float64([[0, 0], [width, 0], [width, height], [0, height]]) @ self.place[:, :2].T + self.place[:, 2]


@dataclass
class Spot:
    """Where the live picture is."""
    state: str                          # FAR, GOOD, CLOSE or LOST
    covered: float = 0.0                # share of it that photos show already
    corners: np.ndarray = None          # on the map
    ready: bool = False                 # good overlap, sharp, and held still


class Guide:
    def __init__(self):
        self.photos = {}                # key -> View; those without a place do not overlap any other
        self._finder = cv2.SIFT_create(DETAILS, contrastThreshold=.01)
        self._matcher = cv2.BFMatcher()
        self._middles = deque(maxlen=STILL_LOOKS)

    def look(self, picture):
        height, width = picture.shape[:2]
        scale = LOOK_AT / width
        small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        found, descriptors = self._finder.detectAndCompute(grey, None)
        if descriptors is None:
            descriptors = np.zeros((0, 128), np.float32)
        descriptors = np.sqrt(descriptors / np.maximum(descriptors.sum(1, keepdims=True), 1e-6))
        points = np.float64([detail.pt for detail in found]).reshape(-1, 2) / scale
        detail = cv2.Laplacian(cv2.GaussianBlur(grey, (0, 0), 1), cv2.CV_32F).std()
        return View((width, height), points, descriptors, float(detail),
                    cv2.resize(small, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA))

    def add(self, key, picture):
        view = self.look(picture)
        view.place, _ = self._find(view) if self._placed() else (np.eye(2, 3), None)
        self.photos = {**self.photos, key: view}

    def remove(self, key):
        self.photos = {k: view for k, view in self.photos.items() if k != key}

    def follow(self, picture):
        """Work out where the live picture is. Call it regularly, as it also watches whether the camera is held still."""
        view = self.look(picture)
        view.place, beside = self._find(view)
        if view.place is None:
            self._middles.clear()
            return Spot(LOST)
        self._middles.append(view.corners.mean(0))
        covered = self._covered(view)
        state = CLOSE if covered > PLENTY else GOOD if covered >= LITTLE else FAR
        moved = np.ptp(np.array(self._middles), 0).max()
        still = len(self._middles) == STILL_LOOKS and moved < STILL * view.size[0]
        return Spot(state, covered, view.corners, state == GOOD and still and view.detail > SHARP_ENOUGH * beside.detail)

    def _placed(self):
        return [view for view in self.photos.values() if view.place is not None]

    def _find(self, view):
        """(place on the map, photo it was recognised by), or (None, None)."""
        best, place, beside = ENOUGH - 1, None, None
        for photo in self._placed():
            if len(view.points) < ENOUGH or len(photo.points) < 2:
                continue
            pairs = [a for a, b in self._matcher.knnMatch(view.descriptors, photo.descriptors, k=2)
                     if a.distance < DISTINCT * b.distance]
            if len(pairs) <= best:
                continue
            fit, agreeing = cv2.estimateAffinePartial2D(
                view.points[[p.queryIdx for p in pairs]], photo.points[[p.trainIdx for p in pairs]],
                ransacReprojThreshold=view.size[0] / 240)
            if fit is None or agreeing.sum() <= best or not 1 / MOST_ZOOM < np.hypot(*fit[0, :2]) < MOST_ZOOM:
                continue
            if _likeness(view, photo, fit) < ALIKE:
                continue
            best, beside = int(agreeing.sum()), photo
            place = (np.vstack([photo.place, [0, 0, 1]]) @ np.vstack([fit, [0, 0, 1]]))[:2]
        return place, beside

    def _covered(self, view, columns=160):
        """Share of a placed view that lies on any photo."""
        width, height = view.size
        rows = round(columns * height / width)
        to_view = cv2.invertAffineTransform(view.place)
        mask = np.zeros((rows, columns), np.uint8)
        for photo in self._placed():
            corners = (photo.corners @ to_view[:, :2].T + to_view[:, 2]) * columns / width
            cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 1)
        return float(mask.mean())


def _likeness(view, photo, fit):
    """Correlation of two pictures where they overlap, if `fit` leads from the first to the second."""
    height, width = photo.thumbnail.shape[:2]
    fit = fit.copy()
    fit[:, :2] *= view.size[0] / view.thumbnail.shape[1]
    fit *= width / photo.size[0]
    moved = cv2.warpAffine(view.thumbnail, fit, (width, height))
    shared = cv2.warpAffine(np.ones(view.thumbnail.shape[:2], np.uint8), fit, (width, height)) > 0
    if shared.sum() < 50:
        return 0.0
    a, b = (cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), 1)[shared].astype(float)
            for image in (moved, photo.thumbnail))
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


class GuideThread:
    """Runs a Guide in the background."""

    def __init__(self, newest):
        """newest: function giving the newest live picture as (count, picture)."""
        self.guide, self.spot = Guide(), None
        self._newest, self._work = newest, deque()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def add(self, key, picture):
        self.spot = None                        # is out of date now
        self._work.append((self.guide.add, key, picture))

    def remove(self, key):
        self.spot = None
        self._work.append((self.guide.remove, key))

    def stop(self):
        self._stop.set()
        self._thread.join(2)

    def _run(self):
        last = 0
        while not self._stop.wait(PAUSE):
            while self._work and not self._stop.is_set():
                action, *values = self._work[0]
                action(*values)
                self._work.popleft()            # only now, so that nobody sees a spot from before it
            count, picture = self._newest()
            if count == last or picture is None or not self.guide.photos:
                continue
            last, spot = count, self.guide.follow(picture)
            if not self._work:
                self.spot = spot
