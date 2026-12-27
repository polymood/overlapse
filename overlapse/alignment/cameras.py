"""The two camera models. Both map between photo pixels and one common "world" the picture is drawn in.

    FlatCameras      the camera moved along something flat; the world is that surface
    PanoramaCameras  the camera turned on the spot; the world is an unrolled cylinder around it

Photos are addressed by their position in the arrays, not by their number in the project.
"""
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

NOWHERE = [-1e6, -1e6, 1.0]     # stand-in for points behind the camera: lands far outside every photo


def rotation_matrix(vector):
    return cv2.Rodrigues(np.asarray(vector, float))[0]


def rotation_vector(matrix):
    return cv2.Rodrigues(matrix)[0].ravel()


def with_ones(points):
    """(..., 2) points -> (..., 3) with a last coordinate of 1."""
    return np.concatenate([points, np.ones(points.shape[:-1] + (1,))], -1)


def undo_lens_bend(points, bend):
    """Photo position (in focal lengths from the middle) -> where a lens without distortion would put it."""
    return points * (1 + bend * (points ** 2).sum(-1, keepdims=True))


def apply_lens_bend(points, bend):
    """Inverse of `undo_lens_bend`."""
    radius_squared = (points ** 2).sum(-1, keepdims=True)
    points = points * np.minimum(1, 1 / np.sqrt(radius_squared + 1e-12))      # far outside: clamp, never fold back
    bent = points.copy()
    for _ in range(4):
        bent = points / (1 + bend * (bent ** 2).sum(-1, keepdims=True))
    return bent


class _Lens:
    """What both models share: from viewing direction to pixel and back."""

    def _to_pixels(self, i, directions):
        flat = directions[..., :2] / directions[..., 2:] * (self.focal[i] / self.unit)
        return apply_lens_bend(flat, self.bend) * self.unit + self.middle[i]

    def _to_directions(self, i, pixels):
        flat = undo_lens_bend((np.asarray(pixels, float) - self.middle[i]) / self.unit, self.bend)
        return with_ones(flat * (self.unit / self.focal[i]))

    def viewpoints(self):
        """World point each photo looks at with its middle."""
        return np.array([self.to_world(i, self.middle[i][None])[0] for i in range(len(self.middle))])


@dataclass
class FlatCameras(_Lens):
    tilt: np.ndarray            # (n, 3) small rotation on top of `turn`
    turn: np.ndarray            # (n,) rotation in the picture plane, radians
    shift: np.ndarray           # (n, 3) camera shift, in `unit`
    focal: np.ndarray           # (n,) pixels
    unit: float                 # typical focal length; keeps the other numbers near 1
    bend: float                 # lens distortion
    middle: np.ndarray          # (n, 2) picture centres
    heights: list = field(default_factory=list)     # one per raised area; negative is closer to the camera
    error: float = 0.0          # median distance between matching details, pixels

    def rotation_and_shift(self, i):
        cos, sin = np.cos(self.turn[i]), np.sin(self.turn[i])
        in_plane = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
        return rotation_matrix(self.tilt[i]) @ in_plane, self.shift[i] * self.unit

    def to_image(self, i, points, height=0.0):
        """World points at some height -> pixels in photo i."""
        rotation, shift = self.rotation_and_shift(i)
        seen = np.asarray(points, float) @ rotation[:, :2].T + rotation[:, 2] * height + shift
        return self._to_pixels(i, np.where(seen[..., 2:] > 1e-3 * self.unit, seen, NOWHERE))

    def to_world(self, i, pixels, height=0.0):
        """Pixels in photo i -> world points, for a surface at some height."""
        rotation, shift = self.rotation_and_shift(i)
        directions = self._to_directions(i, pixels) @ rotation
        camera = -shift @ rotation
        return camera[:2] + directions[..., :2] * ((height - camera[2]) / directions[..., 2:])

    def camera_distance(self):
        return self.shift[:, 2].mean() * self.unit

    def copy(self):
        return replace(self, tilt=self.tilt.copy(), turn=self.turn.copy(), shift=self.shift.copy(),
                       focal=self.focal.copy(), middle=self.middle.copy(), heights=list(self.heights))


@dataclass
class PanoramaCameras(_Lens):
    rotation: np.ndarray        # (n, 3) world -> camera
    focal: np.ndarray           # (n,) pixels
    unit: float                 # radius of the cylinder
    bend: float
    middle: np.ndarray          # (n, 2)
    error: float = 0.0

    def to_image(self, i, points, height=0.0):
        angle, up = np.moveaxis(np.asarray(points, float) / self.unit, -1, 0)
        directions = np.stack([np.sin(angle), up, np.cos(angle)], -1) @ rotation_matrix(self.rotation[i]).T
        return self._to_pixels(i, np.where(directions[..., 2:] > .05, directions, NOWHERE))

    def to_world(self, i, pixels, height=0.0):
        x, y, z = np.moveaxis(self._to_directions(i, pixels) @ rotation_matrix(self.rotation[i]), -1, 0)
        return np.stack([np.arctan2(x, z), y / np.hypot(x, z)], -1) * self.unit
