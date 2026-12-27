"""Where the result ends: finding an object's straight edges, or the largest crop without gaps."""
import cv2
import numpy as np

from .draft import BACKGROUND, SUBJECT, nearest_view
from .outline import SIDES, UNIT_CORNERS, Outline

SAMPLE_STEP = 2.0               # px between samples along an edge
SLOPE_REACH = 3                 # px either side over which an edge is measured


# ---------------------------------------------------------------- first guess for an object
def guess_corners(draft):
    """World corners of the smallest box around the subject, without the bumps shadows add."""
    subject = (draft.seen == SUBJECT).astype(np.uint8)
    if (draft.seen == BACKGROUND).sum() < .01 * subject.sum():
        subject = (draft.seen > 0).astype(np.uint8)         # no background found: everything photographed counts
    subject = cv2.morphologyEx(subject, cv2.MORPH_OPEN, np.ones((15, 15)))
    contours, _ = cv2.findContours(subject, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    box = _clockwise_from_top_left(cv2.boxPoints(cv2.minAreaRect(hull)))

    # Cut back rows and columns that are mostly background
    w, h = int(np.linalg.norm(box[1] - box[0])), int(np.linalg.norm(box[3] - box[0]))
    to_draft = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(box))
    straight = cv2.warpPerspective(subject, to_draft, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    rows, columns = np.nonzero(straight.mean(1) > .5)[0], np.nonzero(straight.mean(0) > .5)[0]
    if len(rows) and len(columns):
        left, right, top, bottom = columns[0], columns[-1] + 1, rows[0], rows[-1] + 1
        cut = np.float32([[[left, top], [right, top], [right, bottom], [left, bottom]]])
        box = cv2.perspectiveTransform(cut, to_draft)[0]
    return draft.to_world(box)


def _clockwise_from_top_left(points):
    middle = points.mean(0)
    points = points[np.argsort(np.arctan2(points[:, 1] - middle[1], points[:, 0] - middle[0]))]
    return np.roll(points, -int(np.argmin(points.sum(1))), 0)


# ---------------------------------------------------------------- plain crop
def crop_corners(draft, everything=False):
    """World corners of the largest rectangle without gaps, or of the one holding everything."""
    photographed = (draft.seen > 0).astype(np.uint8)
    shrink = max(1, max(photographed.shape) // 700)
    small = cv2.resize(photographed, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_NEAREST)
    (x, y), _, angle = cv2.minAreaRect(cv2.findNonZero(small))
    angle = (angle + 45) % 90 - 45
    if abs(angle) > 25 or draft.level:                      # no clear slant: stay level
        angle = 0

    size = int(np.hypot(*small.shape)) + 4
    turn = cv2.getRotationMatrix2D((x, y), angle, 1)
    turn[:, 2] += [size / 2 - x, size / 2 - y]
    turned = cv2.warpAffine(small, turn, (size, size), flags=cv2.INTER_NEAREST)
    if everything:
        rows, columns = np.nonzero(turned.any(1))[0], np.nonzero(turned.any(0))[0]
        left, right, top, bottom = columns[0], columns[-1] + 1, rows[0], rows[-1] + 1
    else:
        left, right, top, bottom = _largest_rectangle(cv2.erode(turned, np.ones((3, 3))))
    corners = np.float64([[left, top], [right, top], [right, bottom], [left, bottom]])
    return draft.to_world((corners - turn[:, 2]) @ np.linalg.inv(turn[:, :2]).T * shrink)


def _largest_rectangle(mask):
    """(left, right, top, bottom) of the largest all-true rectangle.
    Row by row: how far up is every column true, and what is the largest rectangle standing on this row?"""
    height, width = mask.shape
    run = np.zeros(width + 1, int)                          # one extra column of zeros closes the last rectangles
    best_area, best = 0, (0, 1, 0, 1)
    for y in range(height):
        run[:-1] = np.where(mask[y], run[:-1] + 1, 0)
        rising = []                                         # (left end, height) of rectangles still open
        for x in range(width + 1):
            left = x
            while rising and rising[-1][1] >= run[x]:
                left, tall = rising.pop()
                if tall * (x - left) > best_area:
                    best_area, best = tall * (x - left), (left, x, y - tall + 1, y + 1)
            rising.append((left, run[x]))
    return best


# ---------------------------------------------------------------- moving an outline onto the real edges
def snap_to_edges(frames, cameras, outline, reach=130, tolerance=4.0):
    """Move the outline onto the object's edges, searching `reach` px either side of it."""
    outline = Outline(np.array(outline.corners, float), outline.height, trim=outline.trim)
    for attempt in range(3):
        curves, quality = {}, {}
        for side in SIDES:
            curve, quality[side] = _find_edge(frames, cameras, outline, side, reach, tolerance, first=attempt == 0)
            if quality[side] >= .3:
                curves[side] = curve * (-1 if side in ("top", "left") else 1)       # outward -> right or down
        outline.curves, outline.quality = curves, quality
        if attempt < 2:                     # put the corners on the edges found, then measure again from closer by
            trim, outline.trim = outline.trim, 0.0
            corners = outline.world(UNIT_CORNERS[:, 0], UNIT_CORNERS[:, 1])
            outline = Outline(corners, outline.height, quality=quality, trim=trim)
            reach = min(reach, 60) if attempt == 0 else 30
    return outline


def _find_edge(frames, cameras, outline, side, reach, tolerance, first):
    """(curve in px outward over 0..1 along the side, share of the side that fits it)."""
    width, height = outline.size
    length = width if side in ("top", "bottom") else height
    along = np.arange(.03 * length, .97 * length, SAMPLE_STEP)
    outward = np.arange(-reach, reach + 1.0)
    a, o = np.meshgrid(along, outward)
    x, y = {"top": (a, -o), "bottom": (a, height + o), "left": (-o, a), "right": (width + o, a)}[side]
    points = np.stack([x, y, np.ones_like(x)], -1) @ outline.flat_to_world().T
    image, seen = nearest_view(frames, cameras, points[..., :2] / points[..., 2:], outline.height)
    photographed = seen > 0
    if photographed.mean() < .5:
        return None, 0.0

    # At the first look only the parts far from the line surely lie inside or outside
    unsure = reach // 2 if first else 12
    contrast = _inside_outside_contrast(image, photographed, reach - unsure, reach + unsure)
    if contrast is None:
        return None, 0.0
    contrast = cv2.blur(contrast, (7, 1))
    slope = contrast[2 * SLOPE_REACH:] - contrast[:-2 * SLOPE_REACH]
    outward = outward[SLOPE_REACH:-SLOPE_REACH]
    # Where nothing was photographed there is no edge; of several edges prefer those near the line
    away_from_gaps = cv2.erode(photographed.astype(np.uint8), np.ones((15, 1)), borderValue=1)[SLOPE_REACH:-SLOPE_REACH]
    slope = slope * away_from_gaps * (1 - .5 * abs(outward) / reach)[:, None].astype(np.float32)

    thin = max(1, len(along) // 500)
    rows, strength = _strongest_peaks(slope[:, ::thin])
    degree = 3 if length > 1500 else 1
    return _fit_curve(along[::thin] / length, outward[rows], strength, degree, tolerance)


def _inside_outside_contrast(image, photographed, inside_rows, outside_from):
    """One number per pixel that rises from inside to outside. Every edge learns its own colour direction
    (Fisher's linear discriminant) instead of relying on a fixed colour."""
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 1.5).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    inside = lab[:inside_rows][photographed[:inside_rows]]
    outside = lab[outside_from:][photographed[outside_from:]]
    if len(inside) < 500 or len(outside) < 500:
        return None
    spread = np.cov(inside.T) + np.cov(outside.T) + np.eye(3)
    return (lab @ np.linalg.solve(spread, outside.mean(0) - inside.mean(0))).astype(np.float32)


def _strongest_peaks(slope, count=4):
    """The strongest local maxima in every column: (rows, strengths)."""
    peaks = np.where(slope == cv2.dilate(slope, np.ones((11, 1))), slope, -1e9)
    rows = np.argsort(-peaks, 0)[:count]
    return rows, np.maximum(np.take_along_axis(peaks, rows, 0), 0)


def _fit_curve(along, positions, strength, degree, tolerance):
    """Robust polynomial through edge samples. Every sample offers a few candidate positions, one per row, so
    connectors, notches and shadow borders are outvoted. Returns (polynomial, share of samples on it)."""
    nothing = np.zeros(2), 0.0
    count, samples = positions.shape
    strength = strength / (np.median(strength[0]) + 1e-9)
    random, line, most_votes = np.random.default_rng(0), None, 0
    for _ in range(1500):
        i, j = random.choice(samples, 2, False)
        if abs(along[i] - along[j]) < .2:
            continue
        ends = positions[random.integers(count), i], positions[random.integers(count), j]
        trial = np.polyfit(along[[i, j]], ends, 1)
        if abs(trial[0]) > .6 * np.ptp(positions) + 5:
            continue
        close = abs(np.polyval(trial, along) - positions) < 3 * tolerance
        votes = (np.minimum(strength, 1.5) * close).max(0).sum()
        if votes > most_votes:
            most_votes, line = votes, trial
    if line is None:
        return nothing

    curve, allowed, each = line, 3 * tolerance, np.arange(samples)
    for _ in range(8):
        off = abs(np.polyval(curve, along) - positions)
        nearest = off.argmin(0)
        close = off[nearest, each] < allowed
        if close.sum() < 8:
            return nothing
        curve, allowed = np.polyfit(along[close], positions[nearest, each][close], degree), tolerance
    return curve, float((abs(np.polyval(curve, along) - positions).min(0) < tolerance).mean())
