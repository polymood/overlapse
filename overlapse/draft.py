"""Quick, unblended picture of all photos in place, for setting corners and areas on."""
from dataclasses import dataclass

import cv2
import numpy as np

from .alignment.cameras import PanoramaCameras

NOTHING, BACKGROUND, SUBJECT = 0, 1, 255        # what `Draft.seen` holds
GRID = 8                                        # the nearest photo is decided per block of this many pixels
NO_PHOTO = 255


@dataclass
class Draft:
    image: np.ndarray               # BGR
    seen: np.ndarray                # NOTHING, BACKGROUND or SUBJECT for every pixel
    to_world_matrix: np.ndarray     # 2x3: draft pixel -> world
    level: bool = False             # scenery: the horizon is already level

    def to_world(self, pixels):
        matrix = self.to_world_matrix
        return np.asarray(pixels, float) @ matrix[:, :2].T + matrix[:, 2]

    def to_pixels(self, points):
        matrix = self.to_world_matrix
        return (np.asarray(points, float) - matrix[:, 2]) @ np.linalg.inv(matrix[:, :2]).T


def make_draft(frames, cameras, longest=4500):
    corners = []
    for i, frame in enumerate(frames):
        h, w = frame.image.shape[:2]
        corners.append(cameras.to_world(i, np.float64([[0, 0], [w, 0], [w, h], [0, h]])))
    corners = np.vstack(corners)
    low, high = corners.min(0), corners.max(0)
    width, height = high - low
    step = max(1.0, (high - low).max() / longest)
    level = isinstance(cameras, PanoramaCameras)
    if level or 2.2 * width >= height:
        matrix = np.array([[step, 0, low[0]], [0, step, low[1]]])
        columns, rows = int(width / step), int(height / step)
    else:                                       # lay tall strips on their side
        matrix = np.array([[0, step, low[0]], [-step, 0, high[1]]])
        columns, rows = int(height / step), int(width / step)
    pixels = np.stack(np.meshgrid(np.arange(columns), np.arange(rows)), -1)
    image, seen = nearest_view(frames, cameras, pixels @ matrix[:, :2].T + matrix[:, 2], 0)
    return Draft(image, seen, matrix, level)


def nearest_view(frames, cameras, points, height):
    """Look at a grid of world points, each through the photo most directly above it.
    Returns (BGR picture, what was seen)."""
    shape = points.shape[:2]
    owner = _nearest_photo(frames, cameras, points[::GRID, ::GRID], height)
    owner = np.repeat(np.repeat(owner, GRID, 0), GRID, 1)[:shape[0], :shape[1]]
    image, seen = np.zeros(shape + (3,), np.uint8), np.zeros(shape, np.uint8)
    for i in np.unique(owner):
        if i == NO_PHOTO:
            continue
        own = owner == i
        area = bounding_slices(own)
        own = own[area]
        x, y = np.moveaxis(cameras.to_image(i, points[area], height).astype(np.float32), -1, 0)
        image[area][own] = cv2.remap(frames[i].image, x, y, cv2.INTER_LINEAR)[own]
        subject = cv2.remap(frames[i].mask, x, y, cv2.INTER_NEAREST)[own] > 0
        seen[area][own] = np.where(subject, SUBJECT, BACKGROUND)
    return image, seen


def _nearest_photo(frames, cameras, points, height):
    distance = np.stack([np.linalg.norm(points - c, axis=-1) for c in cameras.viewpoints()])
    for i, frame in enumerate(frames):
        x, y = np.moveaxis(cameras.to_image(i, points, height), -1, 0)
        h, w = frame.image.shape[:2]
        distance[i][(x < 4) | (y < 4) | (x > w - 5) | (y > h - 5)] += 1e6
    nearest = distance.argmin(0).astype(np.uint8)
    nearest[distance.min(0) > 1e5] = NO_PHOTO
    return nearest


def bounding_slices(mask):
    """Smallest slices holding all true pixels."""
    rows, columns = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    return np.s_[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]


def photo_footprints(frames, cameras, draft):
    """Outline of every photo in the draft, as (points, index)."""
    along, zero = np.linspace(0, 1, 9)[:-1], np.zeros(8)
    border = np.vstack([np.c_[along, zero], np.c_[zero + 1, along], np.c_[1 - along, zero + 1], np.c_[zero, 1 - along]])
    footprints = []
    for i, frame in enumerate(frames):
        h, w = frame.image.shape[:2]
        points = draft.to_pixels(cameras.to_world(i, border * [w, h]))
        split_by_seam = np.ptp(points[:, 0]) >= .8 * draft.image.shape[1]       # lies across the ends of a full circle
        if not split_by_seam or len(frames) < 4:
            footprints.append((points, i))
    return footprints
