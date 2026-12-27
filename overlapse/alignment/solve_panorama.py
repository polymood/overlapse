"""Exact camera directions for photos taken while turning on the spot."""
import numpy as np
from scipy.optimize import least_squares

from ..progress import silent
from .cameras import (PanoramaCameras, apply_lens_bend, rotation_matrix, rotation_vector, undo_lens_bend, with_ones)
from .matching import find_join_points

MIN_DETAILS = 20
NUDGE = 1e-6
FOCAL, BEND = -2, -1                        # places in the vector of unknowns, after 3 rotations per photo
BEND_PULL = 30
UNKNOWN_LENS_GUESSES = [.55, .8, 1.15, 1.7]     # times the assumed focal length


def solve_panorama(frames, to_root, joins, start=None, report=silent, rough=False):
    """Returns (photo numbers, PanoramaCameras, quality per join)."""
    return _PanoramaSolver(frames, to_root, joins, rough).solve(start, report)


class _PanoramaSolver:
    def __init__(self, frames, to_root, joins, rough):
        self.all_frames, self.to_root, self.rough = frames, to_root, rough
        self.photos = sorted(to_root)
        self.count = len(self.photos)
        self.frames = [frames[i] for i in self.photos]
        self.focal = np.array([f.focal for f in self.frames])
        self.middle = np.array([f.centre for f in self.frames])
        self.unit = float(np.median(self.focal))
        self.lens_known = all(f.photo.focal_35mm for f in self.frames)
        self.focal_pull = 300 if self.lens_known else 1

        find_join_points(frames, joins)
        self.joins = joins
        self.position = {photo: k for k, photo in enumerate(self.photos)}
        usable = [j for j in joins if len(j.first_points) >= MIN_DETAILS]
        if not usable:
            raise ValueError("Not enough matching details between the photos.")
        self._sample(usable)

    def _sample(self, joins):
        random = np.random.default_rng(0)
        limit = 40 if self.rough else int(np.clip(7000 / len(joins), 60, 300))
        rows = [random.permutation(len(j.first_points))[:limit] for j in joins]
        self.first = np.concatenate([np.full(len(r), self.position[j.first]) for j, r in zip(joins, rows)])
        self.second = np.concatenate([np.full(len(r), self.position[j.second]) for j, r in zip(joins, rows)])
        self.first_points = np.concatenate([j.first_points[r] for j, r in zip(joins, rows)]).astype(float)
        self.second_points = np.concatenate([j.second_points[r] for j, r in zip(joins, rows)]).astype(float)

    def solve(self, start, report):
        if start is not None:
            starts = [np.r_[start.rotation.ravel(), np.log(start.focal[0] / self.focal[0]), start.bend]]
        elif self.lens_known:
            starts = [self._start_from_layout(1.0)]
        else:
            starts = [self._start_from_layout(zoom) for zoom in UNKNOWN_LENS_GUESSES]

        best = None
        for x in starts:
            x = self._minimise(x)
            errors = self._errors(x)
            if best is None or np.median(errors) < np.median(best[1]):
                best = x, errors
            report(.5, "Working out camera directions")
        x, errors = best

        rotations = self._rotations(x)
        level = _level_axes(rotations)
        focal = self.focal * np.exp(x[FOCAL])
        radius = float(np.median(focal))        # unrolling at the real focal length keeps the photos' own detail
        cameras = PanoramaCameras(np.array([rotation_vector(r @ level.T) for r in rotations]), focal, radius,
                                  float(x[BEND] * (radius / self.unit) ** 2), self.middle, float(np.median(errors)))
        return self.photos, cameras, self._quality_per_join(errors)

    def _start_from_layout(self, zoom):
        """For a camera turning on the spot, a homography between two photos is a rotation seen through the lens."""
        root = min(self.to_root, key=lambda i: abs(self.to_root[i] - np.eye(3)).sum())
        root_lens = self.all_frames[root].lens_matrix(zoom)
        rotations = []
        for photo, frame in zip(self.photos, self.frames):
            nearly = np.linalg.inv(root_lens) @ self.to_root[photo] @ frame.lens_matrix(zoom)
            u, _, v = np.linalg.svd(nearly * np.sign(np.linalg.det(nearly)))
            rotations.append(rotation_vector((u @ v).T))
        return np.r_[np.ravel(rotations), np.log(zoom), 0]

    # ---- prediction errors
    def _rotations(self, x):
        return np.array([rotation_matrix(v) for v in x[:3 * self.count].reshape(self.count, 3)])

    def _misses(self, x, rows=slice(None), first_rotations=None, second_rotations=None):
        """First photo -> direction -> second photo, minus where the detail was actually found."""
        if first_rotations is None:
            first_rotations = second_rotations = self._rotations(x)
        i, j = self.first[rows], self.second[rows]
        zoom, bend = (self.focal / self.unit * np.exp(x[FOCAL]))[:, None], x[BEND]
        flat = undo_lens_bend((self.first_points[rows] - self.middle[i]) / self.unit, bend) / zoom[i]
        direction = np.einsum("nk,nkl->nl", with_ones(flat), first_rotations[i])
        seen = np.einsum("nkl,nl->nk", second_rotations[j], direction)
        flat = apply_lens_bend(seen[:, :2] / np.maximum(seen[:, 2:], .05) * zoom[j], bend)
        return flat * self.unit + self.middle[j] - self.second_points[rows]

    def _errors(self, x):
        return np.linalg.norm(self._misses(x), axis=1)

    # ---- minimiser
    def _minimise(self, x):
        rows = slice(None)
        scale = np.r_[np.full(3 * self.count, .01), .01, .01]
        for max_error in (None, 12) if self.rough else (None, 12, 4):
            if max_error:
                errors = self._errors(x)
                rows = np.nonzero(errors < max(max_error, np.median(errors) * 1.5))[0]
            anchor = x[:3].copy()               # the first photo pins the world down

            def misses_and_pulls(x):
                return np.r_[self._misses(x, rows).ravel(), x[:3] - anchor, x[FOCAL] * self.focal_pull, x[BEND] * BEND_PULL]

            x = least_squares(misses_and_pulls, x, lambda x: self._slopes(x, rows),
                              loss="soft_l1", x_scale=scale, max_nfev=25).x
        return x

    def _slopes(self, x, rows):
        """A detail depends on two photos only, so all photos can be nudged at once: 8 tries instead of 3 per photo."""
        misses, rotations = self._misses(x, rows), self._rotations(x)
        i, j, each = self.first[rows], self.second[rows], np.arange(len(misses))
        slopes = np.zeros((len(misses), 2, len(x)))
        for k in range(3):
            nudged = x.copy()
            nudged[k:3 * self.count:3] += NUDGE
            moved = self._rotations(nudged)
            slopes[each, :, 3 * i + k] += (self._misses(x, rows, moved, rotations) - misses) / NUDGE
            slopes[each, :, 3 * j + k] += (self._misses(x, rows, rotations, moved) - misses) / NUDGE
        for k in (FOCAL, BEND):
            nudged = x.copy()
            nudged[k] += NUDGE
            slopes[:, :, k] = (self._misses(nudged, rows, rotations, rotations) - misses) / NUDGE
        pulls = np.zeros((5, len(x)))
        pulls[[0, 1, 2], [0, 1, 2]] = 1
        pulls[3, FOCAL], pulls[4, BEND] = self.focal_pull, BEND_PULL
        return np.vstack([slopes.reshape(-1, len(x)), pulls])

    def _quality_per_join(self, errors):
        quality = {}
        for join in self.joins:
            here = (self.first == self.position[join.first]) & (self.second == self.position[join.second])
            if here.any():
                quality[join.photos] = int(here.sum()), float(np.median(errors[here]))
        return quality


def _level_axes(rotations):
    """Rows are right, down and ahead of a world with a level horizon.

    People hold cameras level, so the sideways axes of all photos lie in one plane; its normal is "down"."""
    count = len(rotations)
    side, down = _sideways_and_down(rotations)
    spread, axes = np.linalg.eigh(side.T @ side + 1e-6 * np.eye(3))
    clear_plane = spread[1] > 20 * spread[0] + 1e-3 * count
    y = axes[:, 0] if clear_plane else down / np.linalg.norm(down)
    y = y * np.sign(y @ down)

    ahead = rotations[:, 2].sum(0)
    z = ahead - (ahead @ y) * y
    if np.linalg.norm(z) < .2 * count:              # full circle: start from the middle photo
        middle = rotations[count // 2, 2]
        z = middle - (middle @ y) * y
    z /= np.linalg.norm(z)
    return np.stack([np.cross(y, z), y, z])


def _sideways_and_down(rotations):
    """Sideways axis of every photo and the sum of their down axes. A photo lying on its side is outvoted:
    it is read in the quarter turn that agrees with most others."""
    right, below = rotations[:, 0], rotations[:, 1]
    majority = max(below, key=lambda v: (below @ v > .7).sum())
    quarter_turns = [(right, below), (below, -right), (-right, -below), (-below, right)]
    best = np.argmax([down @ majority for _, down in quarter_turns], 0)
    side = np.array([quarter_turns[turn][0][k] for k, turn in enumerate(best)])
    down = np.array([quarter_turns[turn][1][k] for k, turn in enumerate(best)])
    return side, down.sum(0)
