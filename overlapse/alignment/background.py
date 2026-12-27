"""Telling the subject from the table, mat or wall behind it, by colour."""
import cv2
import numpy as np

LIGHTNESS_RANGE = 16        # how far a pixel may be from a background colour, in Lab units
COLOUR_RANGE = 7


def to_lab(image, shrink):
    small = cv2.resize(image, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def guess_background(frames):
    """Lab colours that fill the photo corners but not the photo middles. Empty if there is no such colour."""
    corners, middles = [], []
    for frame in frames:
        lab = to_lab(frame.image, 16)
        h, w = lab.shape[:2]
        rows, columns = max(2, h // 8), max(2, w // 10)
        patches = lab[:rows, :columns], lab[:rows, -columns:], lab[-rows:, :columns], lab[-rows:, -columns:]
        corners.append(np.vstack([p.reshape(-1, 3) for p in patches]))
        middles.append(lab[h // 4:-h // 4, int(w * .3):int(w * .7)].reshape(-1, 3))
    corners, middles = np.vstack(corners).astype(np.float32), np.vstack(middles).astype(np.float32)

    weights = np.float32([.5, 1.5, 1.5])            # shadows change lightness more than colour
    cv2.setRNGSeed(1)
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, .1)
    _, labels, clusters = cv2.kmeans(corners * weights, 5, None, stop, 3, cv2.KMEANS_PP_CENTERS)
    background = []
    for k, cluster in enumerate(clusters):
        share_of_corners = float((labels == k).mean())
        share_of_middles = float((np.linalg.norm(middles * weights - cluster, axis=1) < 9).mean())
        if share_of_corners > .08 and share_of_middles < .12 * max(1, share_of_corners / .25):
            background.append((cluster / weights).tolist())
    return background


def subject_mask(image, background, tolerance=1.0):
    """255 on the subject, 0 on the background. Everything is subject if no background colours are given."""
    height, width = image.shape[:2]
    everything = np.full((height, width), 255, np.uint8)
    if not background:
        return everything
    lab = cv2.GaussianBlur(to_lab(image, 4), (0, 0), 1.2)
    found = np.zeros(lab.shape[:2], np.uint8)
    for colour in background:
        off = lab - np.float32(colour)
        similar = (np.abs(off[..., 0]) < LIGHTNESS_RANGE * tolerance) & \
                  (np.hypot(off[..., 1], off[..., 2]) < COLOUR_RANGE * tolerance)
        found |= similar.astype(np.uint8)
    found = cv2.morphologyEx(found, cv2.MORPH_CLOSE, np.ones((9, 9)))
    found = cv2.morphologyEx(found, cv2.MORPH_OPEN, np.ones((23, 23)))
    _drop_enclosed_areas(found)
    subject = cv2.morphologyEx(1 - found, cv2.MORPH_OPEN, np.ones((31, 31)))
    if subject.mean() < .05:
        return everything
    return cv2.resize(subject * 255, (width, height), interpolation=cv2.INTER_NEAREST)


def _drop_enclosed_areas(found):
    """Background always reaches the photo border. Clears tiny and enclosed areas in place."""
    height, width = found.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(found)
    for k in range(1, count):
        x, y, w, h, area = stats[k]
        touches_border = x == 0 or y == 0 or x + w == width or y + h == height
        if area < .004 * found.size or not touches_border:
            found[labels == k] = 0
