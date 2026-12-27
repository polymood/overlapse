"""Candidate ways two photos can fit together.

Matching details alone is not enough: on a grid of identical parts, a fit that is one part off matches just as many.
So every pair keeps several candidates, scored by how well the pictures agree on details that occur only once.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from ..progress import silent
from .frames import worker_pool

HALF_SIZE = np.diag([.5, .5, 1.0])
MAX_CANDIDATES = 8
ENOUGH_DETAILS = 30             # a plain match with this many agreeing details is worth something by itself


@dataclass
class Join:
    """Two overlapping photos and the ways they may fit. A fit is a homography from the first to the second."""
    first: int
    second: int
    fits: list
    scores: list
    pick: int = 0                       # which fit is in use
    locked: bool = False                # chosen by the user
    lead: float = 0.0                   # score of the pick minus the best alternative
    first_points: np.ndarray = None     # matching details, in each photo
    second_points: np.ndarray = None

    @property
    def photos(self):
        return self.first, self.second

    def forget_points(self):
        self.first_points = self.second_points = None


def move_point(homography, point):
    x, y, w = homography @ [*point, 1.0]
    return np.array([x / w, y / w])


def distance(a, b):
    return float(np.hypot(*(a - b)))


def _angle(cosine):
    return np.arccos(np.clip(cosine, -1, 1))


# ---------------------------------------------------------------- finding pairs
def find_joins(frames, gpu, report=silent, partners=6):
    """Joins between photos that overlap. partners: how many overlaps to look for per photo."""
    with worker_pool() as pool:
        looks = [gpu.weighted_image(*look) for look in pool.map(_comparison_images, frames)]
        pairs = _promising_pairs(frames, gpu, pool, partners)
        done = []

        def compare(pair):
            join = compare_pair(frames, *pair, gpu, looks)
            done.append(pair)
            report(len(done) / len(pairs), "Comparing overlaps")
            return join

        return [join for join in pool.map(compare, pairs) if join]


def _promising_pairs(frames, gpu, pool, partners):
    """Quick look at every pair with few details. Neighbours in shooting order are always worth a full look."""
    count = len(frames)
    samples = [f.descriptors[np.random.default_rng(0).permutation(len(f.descriptors))[:4000]] for f in frames]
    hits = np.zeros((count, count), int)

    def count_hits(pair):
        i, j = pair
        _, best, second_best = gpu.match(samples[i], frames[j].descriptors)
        hits[i, j] = hits[j, i] = int((_angle(best) < .75 * _angle(second_best)).sum())

    list(pool.map(count_hits, [(i, j) for i in range(count) for j in range(i + 1, count)]))
    pairs = {(i, i + step) for step in (1, 2) for i in range(count - step)}
    for i in range(count):
        for j in map(int, np.argsort(-hits[i])[:partners]):
            if i != j and hits[i, j] >= 25:
                pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


# ---------------------------------------------------------------- one pair
def compare_pair(frames, i, j, gpu, looks):
    """All plausible fits of photo i onto photo j, best first. None if there are none."""
    first, second = frames[i], frames[j]
    plain = _plain_fits(first, second, gpu)
    if not plain:
        return None

    # Every shift that differs from a plain fit by one repeat is a candidate too
    trials = [fit for fit, _ in plain]
    for fit, _ in plain[:2]:
        trials += [fit @ np.float64([[1, 0, dx], [0, 1, dy], [0, 0, 1]]) for dx, dy in first.repeats[:40]]
    first_guess = _score_fits(gpu, looks[i], looks[j], trials)
    first_guess[:len(plain)] = 1

    fits, landed = [], []
    for k in np.argsort(-first_guess)[:len(plain) + 8]:
        _, _, fit, agreeing = match_along(first, second, trials[k], (24, 8), similar=.78, distinct=.95, limit=3000)
        if agreeing < 15 or not _plausible(fit, first, agreeing):
            continue
        spot = move_point(fit, first.centre)
        if all(distance(spot, other) >= 18 for other in landed):
            landed.append(spot)
            fits.append(fit)
    if not fits:                        # few details: keep a clear plain match rather than nothing
        fits = [fit for fit, agreeing in plain[:1] if agreeing >= ENOUGH_DETAILS]
    if not fits:
        return None

    scores = _score_fits(gpu, looks[i], looks[j], fits)
    strong = [move_point(fit, first.centre) for fit, agreeing in plain if agreeing >= ENOUGH_DETAILS]
    for k, fit in enumerate(fits):
        # Strong depth differences spoil the picture comparison; many agreeing details still count a little
        if any(distance(move_point(fit, first.centre), spot) < 40 for spot in strong):
            scores[k] = max(scores[k], .07)
    best = np.argsort(-scores, kind="stable")[:MAX_CANDIDATES]
    return Join(i, j, [fits[k] for k in best], [float(scores[k]) for k in best])


def _plain_fits(first, second, gpu):
    """Up to four fits from matching details alone, as (homography, agreeing details)."""
    partner, best, second_best = gpu.match(first.descriptors, second.descriptors)
    clear = _angle(best) < .8 * _angle(second_best)
    a, b = first.points[clear], second.points[partner[clear]]
    fits = []
    for _ in range(4):                  # take the best fit, set its details aside, look again
        if len(a) < 12:
            break
        fit, agrees = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 4, maxIters=10000, confidence=.999)
        if fit is None:
            break
        agrees = agrees.ravel() > 0
        agreeing = int(agrees.sum())
        if agreeing >= 12 and _plausible(fit, first, agreeing):
            fits.append((fit, agreeing))
        a, b = a[~agrees], b[~agrees]
    return fits


def _plausible(fit, frame, agreeing):
    """Could this be the same surface from another spot? Strong perspective needs many agreeing details."""
    max_growth, max_unevenness = (5.0, 3.0) if agreeing >= 80 else (2.2, 1.8)
    h, w = frame.image.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), fit)[0]
    growth = cv2.contourArea(corners, True) / (w * h)
    if not 1 / max_growth < growth < max_growth or not cv2.isContourConvex(corners):
        return False
    sides = np.linalg.norm(corners - np.roll(corners, -1, 0), axis=1) / [w, h, w, h]
    return sides.max() / max(sides.min(), 1e-6) < max_unevenness


def match_along(first, second, fit, radii, similar=.82, distinct=.85, limit=None):
    """Match again along a fit: only partners close to where it puts them, improving it for every radius.

    similar:  lowest cosine two descriptors may have
    distinct: how clearly the best partner must beat the runner-up nearby (lower is stricter)
    Returns (points in first, points in second, improved fit, agreeing details); empty and 0 if it fails."""
    nothing = np.zeros((0, 2), np.float32)
    if len(first.points) < 30 or len(second.points) < 30:
        return nothing, nothing, fit, 0

    landed = cv2.perspectiveTransform(first.points[None], fit)[0]
    inside = np.nonzero(((landed > -50) & (landed < 2 * second.centre + 50)).all(1))[0]
    if limit and len(inside) > limit:
        inside = inside[np.random.default_rng(0).permutation(len(inside))[:limit]]
    points, descriptors = first.points[inside], first.descriptors[inside].astype(np.float32) / 255

    a = b = nothing
    agreeing = 0
    for radius in radii:
        landed = cv2.perspectiveTransform(points[None], fit)[0] if len(points) else points
        gap, near = second.tree.query(landed, k=8, distance_upper_bound=radius)
        exists = np.isfinite(gap)
        rows = np.nonzero(exists[:, 0])[0]
        if len(rows) < 15:
            return nothing, nothing, fit, 0
        near = np.where(exists[rows], near[rows], 0)
        candidates = second.descriptors[near].astype(np.float32) / 255
        cosine = np.where(exists[rows], np.einsum("nkd,nd->nk", candidates, descriptors[rows]), -1)
        order = np.argsort(-cosine, 1)
        best, runner_up = np.take_along_axis(cosine, order[:, :2], 1).T
        good = (best > similar) & (_angle(best) < distinct * _angle(runner_up))
        own, partner, best = rows[good], near[np.arange(len(rows)), order[:, 0]][good], best[good]

        strongest_first = np.argsort(-best)
        _, once = np.unique(partner[strongest_first], return_index=True)        # each partner only once
        own, partner = own[strongest_first][once], partner[strongest_first][once]
        if len(own) < 15:
            return nothing, nothing, fit, 0
        a, b = points[own], second.points[partner]
        better, agrees = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 3)
        if better is None:
            return nothing, nothing, fit, 0
        fit, agreeing = better, int(agrees.sum())
    return a, b, fit, agreeing


def find_join_points(frames, joins):
    """Matching details of every join along the fit in use. Found once and kept."""
    missing = [join for join in joins if join.first_points is None]
    with worker_pool() as pool:
        found = pool.map(lambda j: match_along(frames[j.first], frames[j.second], j.fits[j.pick], (45, 40)), missing)
        for join, (a, b, _, _) in zip(missing, found):
            join.first_points, join.second_points = a, b


# ---------------------------------------------------------------- judging a fit by the pictures
def _score_fits(gpu, first_look, second_look, fits):
    """How well each fit explains the second photo from the first, 0..1, on one-off details only."""
    halved = [HALF_SIZE @ fit @ np.linalg.inv(HALF_SIZE) for fit in fits]
    score, shared = gpu.correlate(first_look, second_look, halved)
    shared = shared * 4                 # back to working-size pixels
    return np.where(shared < 3000, 0, score * np.minimum(1, np.sqrt(shared / 60000)))


def _comparison_images(frame):
    """(texture, weight) at half size."""
    texture = _texture(frame)
    weight = _one_off_weight(frame, texture)
    return [cv2.resize(x, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for x in (texture, weight)]


def _texture(frame):
    """Fine structure with brightness and contrast evened out."""
    grey = cv2.GaussianBlur(frame.image[..., 1].astype(np.float32), (0, 0), 1.5)
    detail = grey - cv2.GaussianBlur(grey, (0, 0), 10)
    contrast = np.sqrt(cv2.GaussianBlur(detail * detail, (0, 0), 25)) + .7
    return np.clip(detail / contrast, -4, 4)


def _one_off_weight(frame, texture):
    """Low where the photo looks like a shifted copy of itself, so that only details occurring once
    decide between fits that differ by one repeat."""
    inner = (cv2.erode(frame.mask, np.ones((41, 41)), borderValue=255) > 0).astype(np.float32)
    repeated = cv2.resize(_repeat_strength(frame, texture), (texture.shape[1], texture.shape[0]))

    # Bright parts and their glare look alike and move with the light
    darkest_channel = frame.image.min(2).astype(np.float32)
    subject = frame.mask > 0
    typical = float(np.median(darkest_channel[subject])) if subject.any() else 60
    bright = (darkest_channel > max(2.2 * typical, typical + 45)).astype(np.uint8)
    bright = cv2.dilate(cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((9, 9))), np.ones((31, 31)))
    return inner * np.clip(1.25 - 1.6 * repeated, .02, 1) * np.where(bright > 0, .02, 1).astype(np.float32)


def _repeat_strength(frame, texture, scale=4):
    """Per pixel, at a quarter of the size: how well some shifted copy of the photo matches here."""
    small = cv2.resize(texture, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)

    def local_mean(image):
        return cv2.GaussianBlur(image, (0, 0), 3.5)

    variance = local_mean(small * small) + .05
    strength = np.zeros_like(small)
    for dx, dy in frame.repeats[:14]:
        shift = np.float32([[1, 0, dx / scale], [0, 1, dy / scale]])
        copy = cv2.warpAffine(small, shift, small.shape[1::-1])
        for off_x, off_y in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):        # the shift is only roughly known
            moved = np.roll(copy, (off_y, off_x), (0, 1))
            likeness = local_mean(moved * small) / np.sqrt(variance * (local_mean(moved * moved) + .05))
            strength = np.maximum(strength, likeness)
    return strength
