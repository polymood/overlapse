"""Matching brightness and colour between photos: one factor per photo, then slow changes across it."""
import cv2
import numpy as np

from ..colour import to_linear, to_srgb

SLOW = 18                   # px; changes slower than this are light, faster ones are detail


def match_light(plan, pool):
    """Fills in `light` of all pieces. Returns the photos with matched light as sRGB 0..1, by photo number."""
    pictures = dict(zip(plan.pieces, pool.map(lambda i: to_linear(plan.appearance(i)), plan.pieces)))
    factors = _factor_per_photo(plan, pictures)

    def slow_part(i):
        return cv2.GaussianBlur(pictures[i] * factors[i], (0, 0), SLOW) + .0015

    slow = dict(zip(plan.pieces, pool.map(slow_part, plan.pieces)))
    common = np.zeros((plan.height, plan.width, 3), np.float32)
    total = np.zeros((plan.height, plan.width, 1), np.float32)
    for i, piece in plan.pieces.items():
        common[piece.area] += slow[i] * piece.share[..., None]
        total[piece.area] += piece.share[..., None]
    common /= np.maximum(total, 1e-4)

    def finish(i):
        piece = plan.pieces[i]
        piece.light = (np.clip(common[piece.area] / slow[i], .4, 2.5) * factors[i]).astype(np.float32)
        return to_srgb(pictures[i] * piece.light)

    return dict(zip(plan.pieces, pool.map(finish, plan.pieces)))


def _factor_per_photo(plan, pictures):
    """Factors per photo and channel that make all overlaps agree best, by least squares on their logarithms.
    A weak pull towards 1 keeps the overall brightness."""
    count = len(plan.frames)
    equations, wanted = [np.eye(count) * .7], [np.zeros((count, 3))]
    for overlap in plan.overlaps():
        i, j = overlap.first, overlap.second
        both = (plan.pieces[i].share[overlap.first_area] > 0) & (plan.pieces[j].share[overlap.second_area] > 0)

        def typical(picture):
            return np.log(np.median(picture[both][::7] + .002, 0))

        equation = np.zeros(count)
        equation[i], equation[j] = 1, -1
        importance = np.sqrt(min(1, both.sum() / 1e5))
        difference = typical(pictures[j][overlap.second_area]) - typical(pictures[i][overlap.first_area])
        equations.append(equation[None] * importance)
        wanted.append(difference[None] * importance)
    logarithms = np.linalg.lstsq(np.vstack(equations), np.vstack(wanted), rcond=None)[0]
    return np.exp(logarithms).astype(np.float32)
