"""Exact camera positions for photos of something flat.

Every matching detail is sent from one photo onto the surface and from there into the other photo. The solver
moves all cameras until those predictions land where the details were really found. Smaller things mounted on top
("raised areas") get a height of their own.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from ..progress import silent
from .cameras import FlatCameras, apply_lens_bend, undo_lens_bend, with_ones
from .matching import find_join_points

PER_PHOTO = 6               # unknowns per photo: tilt (3), shift (3)
HEIGHT_UNIT = 100           # keeps heights in the same range as the other unknowns
MIN_DETAILS = 25            # joins with fewer matching details are left out
NUDGE = 1e-6                # step for numeric derivatives
RIM = -1                    # details on the rim of a raised area belong to no surface

# Rounds of (largest error a detail may have, how firmly the tilt is held), getting stricter
ROUNDS = [(None, 3.0), (25, 3.0), (9, 3.0), (5, 3.0)]
ROUNDS_WITH_RAISED_AREAS = [(None, 300.0), (60, 300.0), (25, 30.0), (12, 3.0), (5, 3.0)]


@dataclass
class _Details:
    """Matching details: photo, position in it, other photo, position there, and the surface they lie on."""
    first: np.ndarray
    first_points: np.ndarray
    second: np.ndarray
    second_points: np.ndarray
    surface: np.ndarray             # 0 main surface, k raised area k, RIM neither

    def __len__(self):
        return len(self.first)

    def select(self, chosen):
        return _Details(self.first[chosen], self.first_points[chosen],
                        self.second[chosen], self.second_points[chosen], self.surface[chosen])

    def on(self, surface):
        """The same details, all taken to lie on the given surface(s)."""
        return _Details(self.first, self.first_points, self.second, self.second_points,
                        np.broadcast_to(surface, len(self)))

    @staticmethod
    def concatenate(parts):
        return _Details(*(np.concatenate(values) for values in zip(*(vars(p).values() for p in parts))))


def solve_flat(frames, to_root, joins, raised=(), start=None, report=silent, rough=False):
    """Returns (photo numbers, FlatCameras, quality per join).

    to_root: photos to place, with rough positions from the layout (positions unused when `start` is given)
    raised:  Outlines around raised areas, as they appear on the main surface"""
    return _FlatSolver(frames, to_root, joins, raised, start, rough).solve(report)


class _FlatSolver:
    def __init__(self, frames, to_root, joins, raised, start, rough):
        self.photos = sorted(to_root)
        self.frames = [frames[i] for i in self.photos]
        self.count = len(self.photos)
        self.lens_known = all(f.photo.focal_35mm for f in self.frames)
        self.raised, self.rough, self.fresh = raised, rough, start is None
        self.random = np.random.default_rng(0)

        find_join_points(frames, joins)
        position = {photo: k for k, photo in enumerate(self.photos)}
        self.joins = [j for j in joins if len(j.first_points) >= MIN_DETAILS]
        self.details = [
            _Details(np.full(len(j.first_points), position[j.first]), j.first_points,
                     np.full(len(j.first_points), position[j.second]), j.second_points,
                     np.zeros(len(j.first_points), int))
            for j in self.joins]
        self.near_raised = [np.zeros(len(d), int) for d in self.details]      # raised area next to a detail, else 0

        self.focal = np.array([f.focal for f in self.frames])
        self.middle = np.array([f.centre for f in self.frames])
        self.cameras = self._cameras_from_layout(to_root) if start is None else start.copy()

    def solve(self, report):
        self._assign_surfaces(self.cameras)
        common_tilt = np.zeros(2)
        if self.raised:
            # Handheld photos taken in one go share roughly the same tilt. A photo filled by a raised area was
            # first fitted to that area, with a false tilt. So start from the common one, hold it, then let go.
            common_tilt = np.median(self.cameras.tilt[:, :2], 0)
            self.cameras = self._with_common_tilt(self.cameras, common_tilt)
        self._set_reference(common_tilt)

        rounds = ROUNDS_WITH_RAISED_AREAS if self.raised else ROUNDS[:2 if self.rough else 4]
        chosen = [np.arange(len(d)) for d in self.details]
        for k, (max_error, tilt_hold) in enumerate(rounds):
            if max_error:
                self._reassign_surfaces()
                chosen = [np.nonzero(self._errors(self.cameras, d.on(np.maximum(d.surface, 0))) < max_error)[0]
                          for d in self.details]
            report((k + .3) / len(rounds), "Working out camera positions")
            self.cameras = self._minimise(self.cameras, self._sample(chosen), tilt_hold)
        if self.fresh or self.raised:
            self._use_photo_pixels_as_unit()

        sample = self._sample(chosen)
        errors = self._errors(self.cameras, sample)
        self.cameras.error = float(np.median(errors))
        return self.photos, self.cameras, self._quality_per_join(sample, errors)

    # ---- starting point
    def _cameras_from_layout(self, to_root):
        """Read turn, distance and shift of every photo from its homography, ignoring tilt."""
        unit = float(np.median(self.focal))
        turn, shift = np.zeros(self.count), np.zeros((self.count, 3))
        for k, (photo, frame) in enumerate(zip(self.photos, self.frames)):
            middle = cv2.perspectiveTransform(np.float64([[frame.centre]]), to_root[photo])[0][0]
            around = np.float64([[middle, middle + [50, 0], middle + [0, 50]]])
            origin, right, down = cv2.perspectiveTransform(around, np.linalg.inv(to_root[photo]))[0]
            turn[k] = np.arctan2(*(right - origin)[::-1])
            scale = np.sqrt(abs(np.linalg.det(np.c_[right - origin, down - origin]))) / 50
            cos, sin = np.cos(turn[k]), np.sin(turn[k])
            shift[k] = [*(-(np.array([[cos, -sin], [sin, cos]]) @ middle) / unit), 1 / scale]
        shift /= np.median(shift[:, 2])
        return FlatCameras(np.zeros((self.count, 3)), turn, shift, self.focal, unit, 0.0, self.middle)

    def _with_common_tilt(self, cameras, tilt):
        """Same spot under the middle of every photo, same distance, but one tilt for all."""
        level = cameras.copy()
        level.tilt = np.c_[np.tile(tilt, (self.count, 1)), cameras.tilt[:, 2]]
        level.heights = []
        for i in range(self.count):
            spot = np.r_[cameras.to_world(i, self.middle[i][None])[0], 0]
            rotation, shift = cameras.rotation_and_shift(i)
            straight_ahead = np.array([0, 0, (rotation @ spot + shift)[2]])
            level.shift[i] = (straight_ahead - level.rotation_and_shift(i)[0] @ spot) / cameras.unit
        return level

    # ---- which surface a detail lies on
    def _assign_surfaces(self, cameras):
        for details, near in zip(self.details, self.near_raised):
            if not len(details):
                continue
            spots = cameras.to_world(details.first[0], details.first_points)
            for k, area in enumerate(self.raised, 1):
                width, height = area.size
                x, y = (area.fractions(spots) * [width, height]).T
                inside = np.minimum.reduce([x, y, width - x, height - y])        # px from the rim, negative outside
                details.surface[inside > -25] = RIM
                details.surface[inside > 15] = k
                near[inside > -80] = k

    def _reassign_surfaces(self):
        """Cameras have moved since, so the drawn outline no longer cuts exactly. Move a detail to the other
        surface only when that one explains it clearly better."""
        for details, near in zip(self.details, self.near_raised):
            beside = near > 0
            if not beside.any():
                continue
            these = details.select(beside)
            on_main = self._errors(self.cameras, these.on(0))
            on_raised = self._errors(self.cameras, these.on(near[beside]))
            surface = np.where((on_main < 6) & (on_raised > 2 * on_main + 2), 0, these.surface)
            details.surface[beside] = np.where((on_raised < 6) & (on_main > 2 * on_raised + 2), near[beside], surface)

    def _sample(self, chosen):
        """A limited number of the chosen details per join and surface, so no join drowns out the others."""
        limit = 40 if self.rough else int(np.clip(14000 / max(len(self.details), 1), 150, 400))
        parts = []
        for details, rows in zip(self.details, chosen):
            for surface in range(len(self.raised) + 1):
                here = self.random.permutation(rows[details.surface[rows] == surface])
                parts.append(details.select(here[:200 if surface else limit]))
        return _Details.concatenate(parts)

    # ---- prediction errors
    def _errors(self, cameras, details):
        return np.linalg.norm(self._misses(cameras, details), axis=1)

    def _misses(self, cameras, details):
        poses = self._poses(cameras)
        return self._transfer(cameras, details, poses, poses)

    def _poses(self, cameras):
        poses = [cameras.rotation_and_shift(i) for i in range(self.count)]
        return np.array([r for r, _ in poses]), np.array([s for _, s in poses])

    def _transfer(self, cameras, details, first_poses, second_poses):
        """First photo -> surface -> second photo, minus where the detail was actually found."""
        i, j, unit = details.first, details.second, cameras.unit
        rotation_i, shift_i = first_poses[0][i], first_poses[1][i]
        rotation_j, shift_j = second_poses[0][j], second_poses[1][j]
        zoom = (cameras.focal / unit)[:, None]
        height = np.r_[0.0, cameras.heights][details.surface]

        flat = undo_lens_bend((details.first_points - self.middle[i]) / unit, cameras.bend) / zoom[i]
        ray = np.einsum("nk,nkl->nl", with_ones(flat), rotation_i)
        camera = -np.einsum("nk,nkl->nl", shift_i, rotation_i)
        spot = camera + ray * ((height - camera[:, 2]) / ray[:, 2])[:, None]
        seen = np.einsum("nkl,nl->nk", rotation_j, spot) + shift_j
        flat = apply_lens_bend(seen[:, :2] / seen[:, 2:] * zoom[j], cameras.bend)
        return flat * unit + self.middle[j] - details.second_points

    # ---- all unknowns as one vector: 6 per photo, focal correction (log), lens bend, heights
    def _pack(self, cameras):
        heights = cameras.heights if len(cameras.heights) == len(self.raised) else [-30.0] * len(self.raised)
        return np.r_[np.c_[cameras.tilt, cameras.shift].ravel(), np.log(cameras.focal[0] / self.focal[0]),
                     cameras.bend, np.array(heights) / HEIGHT_UNIT]

    def _unpack(self, x):
        shared = PER_PHOTO * self.count
        per_photo = x[:shared].reshape(self.count, PER_PHOTO)
        return FlatCameras(per_photo[:, :3], self.cameras.turn, per_photo[:, 3:], self.focal * np.exp(x[shared]),
                           self.cameras.unit, x[shared + 1], self.middle, list(x[shared + 2:] * HEIGHT_UNIT))

    def _set_reference(self, common_tilt):
        """What the unknowns are gently pulled towards."""
        shift = self.cameras.shift.copy()
        shift[:, 2] = 1.0
        tilt = np.tile([*common_tilt, 0.0], (self.count, 1))
        self.reference = np.r_[np.c_[tilt, shift].ravel(), 0, 0, np.zeros(len(self.raised))]

    def _pull(self, tilt_hold):
        """How firmly each unknown is pulled towards its reference."""
        per_photo = np.tile([tilt_hold, tilt_hold, 20, 1e-3, 1e-3, 10.0], (self.count, 1))
        per_photo[0] = [tilt_hold, tilt_hold, 1e3, 1e3, 1e3, 1e3]       # the first photo pins the world down
        # A flat subject cannot tell focal length from distance, so trust the camera's own figure if there is one
        focal = 3000 if self.lens_known else 100
        return np.r_[per_photo.ravel(), focal, 3, np.full(len(self.raised), .01)]

    # ---- minimiser
    def _minimise(self, cameras, details, tilt_hold, max_steps=30):
        """Levenberg-Marquardt with a soft limit on outliers."""
        pull = self._pull(tilt_hold)

        def evaluate(x):
            misses = self._misses(self._unpack(x), details)
            softened = np.sqrt(1 + (misses ** 2).sum(1))
            return misses, softened, 2 * (softened - 1).sum() + (((x - self.reference) * pull) ** 2).sum()

        x, damping = self._pack(cameras), 1e-3
        misses, softened, cost = evaluate(x)
        for _ in range(max_steps):
            hessian, gradient = self._normal_equations(x, details, misses, softened)
            hessian[np.diag_indices(len(x))] += pull ** 2
            gradient += pull ** 2 * (x - self.reference)
            for _ in range(8):
                step = np.linalg.solve(hessian + damping * np.diag(np.diag(hessian)), -gradient)
                new_misses, new_softened, new_cost = evaluate(x + step)
                if new_cost < cost:
                    break
                damping *= 6
            else:
                break                                       # no step helps any more
            improvement = (cost - new_cost) / cost
            x, misses, softened, cost = x + step, new_misses, new_softened, new_cost
            damping = max(damping / 5, 1e-9)
            if improvement < 1e-6:
                break
        return self._unpack(x)

    def _normal_equations(self, x, details, misses, softened):
        """A detail depends on two photos only, so the equations are summed from small blocks, one per join."""
        slopes = self._slopes(x, details, misses) / np.sqrt(softened)[:, None, None]
        misses = misses / np.sqrt(softened)[:, None]
        hessian, gradient = np.zeros((len(x), len(x))), np.zeros(len(x))
        shared = np.arange(PER_PHOTO * self.count, len(x))
        pair = details.first * self.count + details.second
        for key in np.unique(pair):
            rows = np.nonzero(pair == key)[0]
            i, j = divmod(key, self.count)
            unknowns = np.r_[PER_PHOTO * i + np.arange(PER_PHOTO), PER_PHOTO * j + np.arange(PER_PHOTO), shared]
            block = slopes[rows].reshape(-1, slopes.shape[2])
            hessian[np.ix_(unknowns, unknowns)] += block.T @ block
            gradient[unknowns] += block.T @ misses[rows].ravel()
        return hessian, gradient

    def _slopes(self, x, details, misses):
        """Derivatives by first photo (6), second photo (6) and the shared unknowns.
        All photos are nudged at once, first in their role as first photo, then as second."""
        cameras, photo_unknowns = self._unpack(x), PER_PHOTO * self.count
        poses = self._poses(cameras)
        shared = len(x) - photo_unknowns
        slopes = np.zeros((len(details), 2, 2 * PER_PHOTO + shared))
        for k in range(PER_PHOTO):
            nudged = x.copy()
            nudged[k:photo_unknowns:PER_PHOTO] += NUDGE
            moved = self._poses(self._unpack(nudged))
            slopes[:, :, k] = (self._transfer(cameras, details, moved, poses) - misses) / NUDGE
            slopes[:, :, PER_PHOTO + k] = (self._transfer(cameras, details, poses, moved) - misses) / NUDGE
        for k in range(shared):
            nudged = x.copy()
            nudged[photo_unknowns + k] += NUDGE
            slopes[:, :, 2 * PER_PHOTO + k] = (self._misses(self._unpack(nudged), details) - misses) / NUDGE
        return slopes

    # ---- finishing
    def _use_photo_pixels_as_unit(self):
        """One world unit = one photo pixel, on average: keeps the output size equal to the real detail."""
        sizes = []
        for i in range(self.count):
            a, b, c = self.cameras.to_world(i, self.middle[i] + np.float64([[0, 0], [20, 0], [0, 20]]))
            sizes.append(np.sqrt(abs(np.linalg.det(np.c_[b - a, c - a]))) / 20)
        self.cameras.shift = self.cameras.shift / np.median(sizes)
        self.cameras.heights = [height / np.median(sizes) for height in self.cameras.heights]

    def _quality_per_join(self, details, errors):
        """(first, second) -> (details in use, their median error)."""
        quality = {}
        for join, own in zip(self.joins, self.details):
            here = (details.first == own.first[0]) & (details.second == own.second[0])
            quality[join.photos] = int(here.sum()), float(np.median(errors[here])) if here.any() else np.inf
        return quality
