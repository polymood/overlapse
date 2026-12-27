"""What to cut away: everything around the object's own shape, and round holes. All positions at working size."""
import cv2
import numpy as np

from ..alignment.background import subject_mask
from ..colour import to_srgb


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


def alpha_tile(shape, holes, x, y, width, height, scale):
    """How much of each pixel stays, 0..1, for a tile of the result at `scale` times the working size.

    shape: mask at working size, or None. holes: (x, y, radius) at working size."""
    alpha = np.ones((height, width), np.float32)
    if shape is not None:
        columns, rows = np.meshgrid((np.arange(x, x + width) + .5) / scale - .5,
                                    (np.arange(y, y + height) + .5) / scale - .5)
        mask = cv2.remap(shape, columns.astype(np.float32), rows.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        alpha = np.clip((mask / 255 - .5) * 2 * scale + .5, 0, 1).astype(np.float32)
    for hole_x, hole_y, radius in holes:
        cx, cy, radius = hole_x * scale - x, hole_y * scale - y, radius * scale
        left, right = int(max(0, cx - radius - 2)), int(min(width, cx + radius + 3))
        top, bottom = int(max(0, cy - radius - 2)), int(min(height, cy + radius + 3))
        if left < right and top < bottom:
            columns, rows = np.meshgrid(np.arange(left, right) + .5 - cx, np.arange(top, bottom) + .5 - cy)
            alpha[top:bottom, left:right] *= np.clip(np.hypot(columns, rows) - radius + .5, 0, 1)
    return alpha
