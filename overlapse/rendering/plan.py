"""The plan of the result: for every photo, which part of it is shown where, with what light and what weight."""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from ..alignment.frames import worker_pool
from ..draft import bounding_slices
from ..progress import silent
from .flow import correct_small_shifts
from .light import match_light
from .ownership import STEP, work_out_ownership
from .seams import place_seams

SMALLEST_OVERLAP = 16       # px


@dataclass
class Piece:
    """One photo's part of the result. All arrays cover the same rectangle, at working size."""
    x: int                          # where the rectangle sits in the result
    y: int
    source: np.ndarray              # (h, w, 4) position in the photo: on the main surface, on the raised one
    share: np.ndarray               # (h, w) ownership; the shares of all photos sum to 1
    light: np.ndarray = None        # (h, w, 3) factor that matches its light to the others
    weight: np.ndarray = None       # (h, w) final blend weight, after placing the seams

    @property
    def right(self):
        return self.x + self.share.shape[1]

    @property
    def bottom(self):
        return self.y + self.share.shape[0]

    @property
    def area(self):
        """Slices of the result covered by this piece."""
        return np.s_[self.y:self.bottom, self.x:self.right]

    def local(self, left, right, top, bottom):
        """Slices of this piece covering an area of the result."""
        return np.s_[top - self.y:bottom - self.y, left - self.x:right - self.x]


@dataclass
class Overlap:
    """Where two photos both have a share."""
    first: int
    second: int
    first_area: tuple               # slices into the first piece
    second_area: tuple
    x: int                          # position in the result
    y: int


class RenderPlan:
    def __init__(self, frames, cameras, outline, raised=(), keep_whole=(), report=silent):
        """raised:     Outlines at their own height
        keep_whole: boxes seams should avoid, as fractions (left, right, top, bottom) of the result"""
        self.frames, self.cameras, self.outline = frames, cameras, outline
        self.width, self.height = (int(round(side)) for side in outline.size)
        ownership = work_out_ownership(frames, cameras, outline, self.width, self.height, keep_whole)
        self.shares, self.covered = ownership.shares, ownership.covered
        self.undivided_failed = ownership.undivided_failed
        report(.08, "Planning")

        self.raised, self.raised_rects = [], []         # rects: (left, right, top, bottom) in the result
        for area in raised:
            rect = self._raised_rect(area)
            if rect:
                self.raised.append(area)
                self.raised_rects.append(rect)

        with worker_pool() as pool:
            shown = [i for i in range(len(frames)) if (self.shares[i] > 0).any()]
            self.pieces = dict(zip(shown, pool.map(self._make_piece, shown)))
            report(.25, "Planning")
            correct_small_shifts(self, pool)
            report(.55, "Matching light")
            matched = match_light(self, pool)
            report(.75, "Placing seams")
            place_seams(self, matched, keep_whole, pool)
        report(1.0, "Placing seams")

    def _raised_rect(self, area):
        """Where a raised area appears in the result. Seen slightly from the side it covers a bit more than its
        true outline; it is stretched by those few pixels so that its rim is never shown twice."""
        along, zero = np.linspace(0, 1, 120), np.zeros(120)
        left = self._rim_positions(area, zero, along, axis=0)
        right = self._rim_positions(area, zero + 1, along, axis=0)
        top = self._rim_positions(area, along, zero, axis=1)
        bottom = self._rim_positions(area, along, zero + 1, axis=1)
        if not (left and right and top and bottom):
            return None
        return min(left) - .5, max(right) + .5, min(top) - .5, max(bottom) + .5

    def _rim_positions(self, area, across, down, axis):
        """x (axis 0) or y (axis 1) in the result at which any photo shows this rim of a raised area."""
        rim, positions = area.world(across, down), []
        rows, columns = self.shares.shape[1:]
        for i in range(len(self.frames)):
            on_main_surface = self.cameras.to_world(i, self.cameras.to_image(i, rim, area.height))
            spots = self.outline.fractions(on_main_surface) * [self.width, self.height]
            column = np.clip((spots[:, 0] / STEP).astype(int), 0, columns - 1)
            row = np.clip((spots[:, 1] / STEP).astype(int), 0, rows - 1)
            positions += list(spots[self.shares[i][row, column] > .02, axis])
        return positions

    def raised_alpha(self, x, y):
        """1 on raised areas, 0 elsewhere, soft over one pixel, for pixel centres x (columns) and y (rows)."""
        alpha = np.zeros((len(y), len(x)), np.float32)
        for left, right, top, bottom in self.raised_rects:
            across = np.minimum(np.clip(x - left + .5, 0, 1), np.clip(right - x + .5, 0, 1))
            down = np.minimum(np.clip(y - top + .5, 0, 1), np.clip(bottom - y + .5, 0, 1))
            alpha = np.maximum(alpha, np.minimum(across[None], down[:, None]))
        return alpha.astype(np.float32)

    def _make_piece(self, i):
        area = bounding_slices(self.shares[i] > 0)
        top, bottom = max(0, (area[0].start - 1) * STEP), min(self.height, (area[0].stop + 1) * STEP)
        left, right = max(0, (area[1].start - 1) * STEP), min(self.width, (area[1].stop + 1) * STEP)
        x, y = np.arange(left, right) + .5, np.arange(top, bottom) + .5
        across, down = np.meshgrid(x / self.width, y / self.height)
        on_main = self.cameras.to_image(i, self.outline.world(across, down))
        on_raised = on_main.copy()
        for area, (l, r, t, b) in zip(self.raised, self.raised_rects):
            inside = ((across * self.width > l - 6) & (across * self.width < r + 6) &
                      (down * self.height > t - 6) & (down * self.height < b + 6))
            if inside.any():
                spots = area.world((across[inside] * self.width - l) / (r - l), (down[inside] * self.height - t) / (b - t))
                on_raised[inside] = self.cameras.to_image(i, spots, area.height)
        grid_x, grid_y = np.meshgrid((x - .5) / STEP, (y - .5) / STEP)
        share = cv2.remap(self.shares[i], grid_x.astype(np.float32), grid_y.astype(np.float32), cv2.INTER_LINEAR)
        return Piece(left, top, np.concatenate([on_main, on_raised], -1).astype(np.float32), share)

    # ---- used by the steps
    def appearance(self, i):
        """Photo i as it appears in the result, 8 bit BGR."""
        piece, image = self.pieces[i], self.frames[i].image

        def look_up(source):
            return cv2.remap(image, source[..., 0] - .5, source[..., 1] - .5, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)

        picture = look_up(piece.source[..., :2])
        if self.raised_rects:
            alpha = self.raised_alpha(np.arange(piece.x, piece.right) + .5, np.arange(piece.y, piece.bottom) + .5)
            if alpha.max() > 0:
                alpha = alpha[..., None]
                picture = (picture * (1 - alpha) + look_up(piece.source[..., 2:]) * alpha + .5).astype(np.uint8)
        return picture

    def overlaps(self):
        found = []
        for i, j in combinations(self.pieces, 2):
            a, b = self.pieces[i], self.pieces[j]
            left, right = max(a.x, b.x), min(a.right, b.right)
            top, bottom = max(a.y, b.y), min(a.bottom, b.bottom)
            if min(right - left, bottom - top) < SMALLEST_OVERLAP:
                continue
            both = (a.share[a.local(left, right, top, bottom)] > 0) & (b.share[b.local(left, right, top, bottom)] > 0)
            if both.sum() <= 400:
                continue
            rows, columns = bounding_slices(both)
            left, right = left + columns.start, left + columns.stop
            top, bottom = top + rows.start, top + rows.stop
            if min(right - left, bottom - top) >= SMALLEST_OVERLAP:
                area = left, right, top, bottom
                found.append(Overlap(i, j, a.local(*area), b.local(*area), left, top))
        return found

    def shown_photo(self):
        """Number of the photo shown at each pixel of the result, -1 for none."""
        best = np.zeros((self.height, self.width), np.float32)
        photo = np.full((self.height, self.width), -1, np.int16)
        for i, piece in self.pieces.items():
            wins = piece.weight > best[piece.area]
            best[piece.area][wins] = piece.weight[wins]
            photo[piece.area][wins] = i
        return photo
