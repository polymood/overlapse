"""Focus stacking: several shots of the same spot, each focused at a different depth, become one that is sharp all over."""
import cv2
import numpy as np

from .photos import read_photo
from .progress import portion, silent

ALIGN_SIZES = 240, 960          # long side in px while lining up, coarse to fine
WORST_AGREEMENT = .6            # correlation below this: the shots do not show the same spot
COARSEST = 24                   # px, short side of the last pyramid level


def merge_focus(paths, report=silent):
    """Merge shots taken in order of focus. The result lines up with the middle one. Returns a BGR picture."""
    if len(paths) < 2:
        raise ValueError("A focus stack needs at least two shots.")
    shots = [read_photo(path) for path in paths]
    if len({shot.shape for shot in shots}) > 1:
        raise ValueError("All shots of a focus stack need the same size.")
    middle = len(shots) // 2
    fits = _line_up(shots, middle, portion(report, 0, .6, "Lining up the shots"))
    return _merge(shots, fits, middle, portion(report, .6, .4, "Merging the sharp parts"))


# ================================================================ lining up
def _line_up(shots, middle, report):
    """For every shot, the 3x3 matrix from pixels of the middle shot to its own.
    Focusing changes the magnification a little. Neighbours are blurred alike, so each is matched to the next one."""
    greys = [cv2.cvtColor(shot, cv2.COLOR_BGR2GRAY) for shot in shots]
    fits = {middle: np.eye(3)}
    outwards = [(i, i - 1) for i in range(middle + 1, len(shots))] + [(i, i + 1) for i in range(middle - 1, -1, -1)]
    for done, (number, neighbour) in enumerate(outwards):
        report(done / len(outwards))
        fit, agreement = _fit_between(greys[neighbour], greys[number])
        if agreement < WORST_AGREEMENT:
            raise ValueError(f"Shots {min(number, neighbour) + 1} and {max(number, neighbour) + 1} of the focus stack do "
                             "not line up. Move only the focus between shots, in small steps.")
        fits[number] = fit @ fits[neighbour]
    return [fits[number] for number in range(len(shots))]


def _fit_between(target, source):
    """(3x3 matrix from target to source pixels, how well they agree from 0 to 1)"""
    fit, agreement = np.eye(3), 0.0
    stop = cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5
    for size in ALIGN_SIZES:
        scale = min(1.0, size / max(target.shape))
        small = [cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for image in (target, source)]
        to_small = np.diag([scale, scale, 1.0])
        start = (to_small @ fit @ np.linalg.inv(to_small))[:2].astype(np.float32)
        try:
            agreement, found = cv2.findTransformECC(*small, start, cv2.MOTION_AFFINE, stop, None, 5)
        except cv2.error:                       # did not converge
            return fit, 0.0
        fit = np.linalg.inv(to_small) @ np.vstack([found, [0, 0, 1]]) @ to_small
    return fit, agreement


# ================================================================ merging
def _merge(shots, fits, middle, report):
    """Takes every level of detail from the shot where it is strongest."""
    height, width = shots[0].shape[:2]
    depth = max(1, int(np.log2(min(height, width) / COARSEST)))
    details, strongest = [None] * depth, [None] * depth
    base, base_weight = 0, 0
    reference = shots[middle].astype(np.float32)

    for number, (shot, fit) in enumerate(zip(shots, fits)):
        report(number / len(shots))
        inside = np.ones((height, width), np.float32)
        image = shot.astype(np.float32)
        if number != middle:
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            image = cv2.warpAffine(image, fit[:2], (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REFLECT)
            inside = cv2.warpAffine(inside, fit[:2], (width, height), flags=flags)
            known = (inside > .999).astype(np.uint8)
            # Automatic exposure may have changed between shots
            image *= np.float32(cv2.mean(reference, known)[:3]) / np.maximum(cv2.mean(image, known)[:3], 1)

        for level in range(depth):
            smaller = cv2.pyrDown(image)
            detail = image - cv2.pyrUp(smaller, dstsize=image.shape[1::-1])
            # Averaged over a neighbourhood, so that noise does not decide
            strength = cv2.GaussianBlur((detail * detail).sum(2), (0, 0), 2)
            strength[inside < .999] = -1            # beyond the rim of this shot
            if details[level] is None:
                details[level], strongest[level] = detail, strength
            else:
                better = strength > strongest[level]
                details[level][better], strongest[level][better] = detail[better], strength[better]
            image, inside = smaller, cv2.pyrDown(inside)
        weight = np.maximum(inside, 1e-4)[..., None]
        base, base_weight = base + image * weight, base_weight + weight

    image = base / base_weight
    for detail in reversed(details):
        image = cv2.pyrUp(image, dstsize=detail.shape[1::-1]) + detail
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def mark_sharp(rgb, colour=(255, 60, 220), limit=9):
    """Colour what is in focus, for turning the focus by eye. Returns a new picture."""
    half = cv2.resize(rgb, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    grey = cv2.GaussianBlur(cv2.cvtColor(half, cv2.COLOR_RGB2GRAY), (0, 0), .8)
    detail = cv2.convertScaleAbs(cv2.Laplacian(grey, cv2.CV_16S))
    sharp = cv2.resize((detail > limit).astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    marked = rgb.copy()
    marked[sharp > 0] = colour
    return marked
