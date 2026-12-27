"""The outline of the result: four corners in the world, plus a gentle curve per edge that takes out leftover bow."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .alignment.cameras import with_ones

SIDES = ("top", "right", "bottom", "left")
UNIT_CORNERS = np.float64([[0, 0], [1, 0], [1, 1], [0, 1]])


@dataclass
class Outline:
    corners: np.ndarray                             # (4, 2) top left, top right, bottom right, bottom left
    height: float = 0.0                             # height of the surface it lies on
    curves: dict = field(default_factory=dict)      # side -> polynomial: px outside the straight line, over 0..1
    quality: dict = field(default_factory=dict)     # side -> share of the edge that fits its curve
    trim: float = 0.0                               # px shaved off all round
    apparent: np.ndarray = None                     # raised areas: corners as they appear on the main surface

    @property
    def size(self):
        (a, b, c, d), length = np.asarray(self.corners, float), np.linalg.norm
        return (length(b - a) + length(c - d)) / 2, (length(d - a) + length(c - b)) / 2

    def flat_to_world(self):
        """Homography from a plain rectangle of this size to the world."""
        w, h = self.size
        return cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(self.corners))

    def world(self, across, down):
        """Position in the result, as fractions 0..1 -> world."""
        left, right, top, bottom = self._bounds(across, down)
        flat = np.stack([left + across * (right - left), top + down * (bottom - top), np.ones_like(left)], -1)
        points = flat @ self.flat_to_world().T
        return points[..., :2] / points[..., 2:]

    def fractions(self, points):
        """World -> position in the result, as fractions 0..1."""
        flat = with_ones(points) @ np.linalg.inv(self.flat_to_world()).T
        x, y = flat[..., 0] / flat[..., 2], flat[..., 1] / flat[..., 2]
        w, h = self.size
        across, down = x / w, y / h
        for _ in range(3):              # the curves depend on the answer, so approach it
            left, right, top, bottom = self._bounds(across, down)
            across, down = (x - left) / (right - left), (y - top) / (bottom - top)
        return np.stack([across, down], -1)

    def _bounds(self, across, down):
        w, h = self.size
        return (self._bow("left", down) + self.trim, w + self._bow("right", down) - self.trim,
                self._bow("top", across) + self.trim, h + self._bow("bottom", across) - self.trim)

    def _bow(self, side, along):
        if side not in self.curves:
            return np.zeros_like(along, float)
        return np.polyval(self.curves[side], np.clip(along, 0, 1))

    def turned(self, quarter_turns):
        """The same area with another corner as top left, which turns the result."""
        return Outline(np.roll(np.asarray(self.corners, float), quarter_turns, 0), self.height, trim=self.trim)
