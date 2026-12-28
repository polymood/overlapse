"""What to cut away: everything around the object's own shape, areas drawn by hand, and round holes.
All positions at working size."""
from dataclasses import dataclass

import cv2
import numpy as np

from ..alignment.background import subject_mask
from ..colour import to_srgb

CUT_KINDS = "rectangle", "ellipse", "polygon"
FINENESS = 4                    # steps per pixel in which the rim of a cut is drawn


@dataclass
class Cut:
    """An area drawn by hand."""
    kind: str                   # one of CUT_KINDS
    keep: bool                  # keep only this, or take this away
    points: list                # [x, y] corners; an ellipse touches the middle of all four sides

    def outline(self):
        """(n, 2) points along the rim."""
        points = np.array(self.points, float)
        if self.kind != "ellipse":
            return points
        angle = np.linspace(0, 2 * np.pi, 361)[:-1]
        circle = np.float32(np.c_[np.cos(angle), np.sin(angle)])[None]
        square = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        return cv2.perspectiveTransform(circle, cv2.getPerspectiveTransform(square, np.float32(points)))[0].astype(float)


def kept_area(cuts, width, height, scale):
    """(left, top, right, bottom) of the part that is left, for a result of this size at `scale` times working size."""
    kept = [cut.outline() * scale for cut in cuts if cut.keep]
    if not kept:
        return 0, 0, width, height
    points = np.vstack(kept)
    left, top = np.clip(np.floor(points.min(0)), 0, [width - 1, height - 1]).astype(int)
    right, bottom = np.clip(np.ceil(points.max(0)), [left + 1, top + 1], [width, height]).astype(int)
    return int(left), int(top), int(right), int(bottom)


def _inside(cut, x, y, width, height, scale):
    """How much of each pixel of a tile lies inside a cut, 0..1. Worked out row by row, and not with OpenCV, whose
    polygons come out a little different depending on where the tile's rim is."""
    start = cut.outline() * scale - [x, y]
    share = np.zeros((height, width), np.float32)
    top, bottom = np.clip([np.floor(start[:, 1].min()), np.ceil(start[:, 1].max())], 0, height).astype(int)
    if top >= bottom:
        return share
    end = np.roll(start, -1, 0)
    rows = ((np.arange(top * FINENESS, bottom * FINENESS) + .5) / FINENESS)[:, None]
    crossed = (start[:, 1] <= rows) != (end[:, 1] <= rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        across = start[:, 0] + (rows - start[:, 1]) * ((end - start)[:, 0] / (end - start)[:, 1])
    across = np.sort(np.where(crossed, across, np.inf), 1)[:, :crossed.sum(1).max()]

    # Going right, every other crossing enters the area and the next one leaves it
    row, order = np.nonzero(np.isfinite(across))
    position, step = np.clip(across[row, order], 0, width), np.where(order % 2, -1.0, 1.0)
    pixel = position.astype(int)
    first = pixel + 1 - position                    # share of the pixel right of the crossing
    at, columns = row // FINENESS * (width + 2) + pixel, width + 2
    change = np.bincount(at, first * step, (bottom - top) * columns)
    change += np.bincount(at + 1, (1 - first) * step, (bottom - top) * columns)
    share[top:bottom] = np.clip(change.reshape(-1, columns).cumsum(1)[:, :width] / FINENESS, 0, 1)
    return share


def find_shape(picture, background, tolerance):
    """Mask (255 inside, soft rim) of the object in a linear-light picture."""
    image = (to_srgb(picture) * 255).astype(np.uint8)
    border = 160                    # the strip of background may be thin: widen it for the search
    wide = cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_REPLICATE)
    by_colour = subject_mask(wide, background, tolerance)[border:-border, border:-border]

    # Refine the rim with GrabCut at half size, keeping what is far from it
    small = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    by_colour = cv2.resize(by_colour, small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    labels = np.full(by_colour.shape, cv2.GC_PR_FGD, np.uint8)
    labels[by_colour == 0] = cv2.GC_PR_BGD
    labels[cv2.erode(by_colour, np.ones((25, 25)), borderValue=0) > 0] = cv2.GC_FGD
    labels[cv2.erode(255 - by_colour, np.ones((25, 25)), borderValue=255) > 0] = cv2.GC_BGD
    if (labels == cv2.GC_BGD).any() and (labels == cv2.GC_FGD).any():
        cv2.setRNGSeed(0)
        cv2.grabCut(small, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)

    inside = _largest_part(((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8) * 255)
    inside = cv2.GaussianBlur(cv2.morphologyEx(inside, cv2.MORPH_CLOSE, np.ones((9, 9))), (0, 0), 2)
    return cv2.resize(inside, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)


def _largest_part(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return mask
    return ((labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()) * 255).astype(np.uint8)


def find_hole(picture, x, y, reach=70):
    """Round hole around a point: ((x, y, radius), True), or a plain circle there and False."""
    zoom = 2
    left, top = int(max(0, x - reach)), int(max(0, y - reach))
    around = picture[top:int(y + reach), left:int(x + reach)]
    grey = (np.clip(around / np.percentile(around, 97), 0, 1) ** .6)[..., 1]
    grey = cv2.resize((grey * 255).astype(np.uint8), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    circles = cv2.HoughCircles(cv2.GaussianBlur(grey, (0, 0), 2), cv2.HOUGH_GRADIENT_ALT, 1.5, 20, param1=60, param2=.4,
                               minRadius=5 * zoom, maxRadius=int(.9 * reach) * zoom)
    nearest, hole = np.inf, None
    if circles is not None:
        for cx, cy, radius in circles.reshape(-1, circles.shape[-1])[:, :3]:
            cx, cy, radius = (cx + .5) / zoom + left, (cy + .5) / zoom + top, radius / zoom
            distance = np.hypot(cx - x, cy - y)
            if distance < min(radius + 6, nearest):
                nearest, hole = distance, (float(cx), float(cy), float(radius))
    return (hole, True) if hole else ((float(x), float(y), 25.0), False)


def alpha_tile(shape, holes, x, y, width, height, scale, cuts=()):
    """How much of each pixel stays, 0..1, for a tile of the result at `scale` times the working size.

    shape: mask at working size, or None. holes: (x, y, radius) at working size.
    cuts: areas drawn by hand. With any to keep, only those stay; then the others are taken away."""
    alpha = np.ones((height, width), np.float32)
    if shape is not None:
        columns, rows = np.meshgrid((np.arange(x, x + width) + .5) / scale - .5,
                                    (np.arange(y, y + height) + .5) / scale - .5)
        mask = cv2.remap(shape, columns.astype(np.float32), rows.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        alpha = np.clip((mask / 255 - .5) * 2 * scale + .5, 0, 1).astype(np.float32)
    kept = [_inside(cut, x, y, width, height, scale) for cut in cuts if cut.keep]
    if kept:
        alpha *= np.max(kept, 0)
    for cut in cuts:
        if not cut.keep:
            alpha *= 1 - _inside(cut, x, y, width, height, scale)
    for hole_x, hole_y, radius in holes:
        cx, cy, radius = hole_x * scale - x, hole_y * scale - y, radius * scale
        left, right = int(max(0, cx - radius - 2)), int(min(width, cx + radius + 3))
        top, bottom = int(max(0, cy - radius - 2)), int(min(height, cy + radius + 3))
        if left < right and top < bottom:
            columns, rows = np.meshgrid(np.arange(left, right) + .5 - cx, np.arange(top, bottom) + .5 - cy)
            alpha[top:bottom, left:right] *= np.clip(np.hypot(columns, rows) - radius + .5, 0, 1)
    return alpha
