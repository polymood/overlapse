"""Every photo's share of every spot of the result.

The nearest photo owns a spot. Around the halfway line between two photos ownership fades from one to the other;
this band is where their seam may run.
"""
from dataclasses import dataclass

import cv2
import numpy as np

STEP = 8                    # shares are worked out on a grid this coarse
WIDEST_FADE = 170           # px either side of the halfway line
KEEP_WHOLE_FADE = 90        # px around a part that has to come from one photo


@dataclass
class Ownership:
    shares: np.ndarray          # (photos, rows, columns) on the coarse grid; sums to 1
    covered: np.ndarray         # 1 where the result shows anything, full resolution
    undivided_failed: list      # parts to keep whole that no single photo shows completely


def work_out_ownership(frames, cameras, outline, width, height, keep_whole):
    x, y = np.arange(0, width + STEP, STEP), np.arange(0, height + STEP, STEP)
    points = outline.world(*np.meshgrid(x / width, y / height))
    usable = [_distance_from_rim(frame, cameras.to_image(i, points)) for i, frame in enumerate(frames)]
    viewpoints = cameras.viewpoints()
    squared = [((points - v) ** 2).sum(-1) for v in viewpoints]
    shares = _nearest_with_fade(viewpoints, squared, usable)

    failed = []
    for box in keep_whole:
        left, right, top, bottom = box
        outside_x = np.maximum(np.maximum(left * width - x, x - right * width), 0)
        outside_y = np.maximum(np.maximum(top * height - y, y - bottom * height), 0)
        distance = np.hypot(outside_x[None], outside_y[:, None])
        if (distance < STEP).any():
            shares, complete = _give_to_one_photo(shares, distance, usable, squared)
            if not complete:
                failed.append(box)

    total = shares.sum(0)
    covered = cv2.resize((total > .02).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return Ownership((shares / np.maximum(total, 1e-6)).astype(np.float32), covered, failed)


def _distance_from_rim(frame, positions):
    """0 at the rim of the photo and beyond, 1 well inside."""
    x, y = positions[..., 0], positions[..., 1]
    h, w = frame.image.shape[:2]
    return np.clip((np.minimum.reduce([x, y, w - x, h - y]) - 8) / 40, 0, 1)


def _nearest_with_fade(viewpoints, squared, usable):
    count = len(viewpoints)
    apart = np.linalg.norm(viewpoints[:, None] - viewpoints[None], axis=-1) + np.eye(count) * 1e9
    fade = np.minimum(.42 * apart, WIDEST_FADE)
    shares = []
    for i in range(count):
        share = usable[i].copy()
        for j in range(count):
            if j != i:
                beyond_halfway = (squared[j] - squared[i]) / (2 * apart[i, j])      # px, positive on i's side
                own = np.clip(beyond_halfway / fade[i, j] * .5 + .5, 0, 1)
                share *= np.maximum(own, 1 - usable[j])
        shares.append(share)
    return np.array(shares)


def _give_to_one_photo(shares, distance, usable, squared):
    """The photo most directly above the box that shows all of it gets the box and a fading rim around it,
    which is where the seams then go. Returns (shares, whether it really shows all of it)."""
    box = distance < STEP
    photo = max(range(len(shares)),
                key=lambda i: (round(float(usable[i][box].mean()), 2), -float(squared[i][box].mean())))
    claim = np.clip(1.15 - distance / KEEP_WHOLE_FADE, 0, 1) * usable[photo]
    normalised = shares / np.maximum(shares.sum(0), 1e-6)
    changed = normalised * (1 - claim)
    changed[photo] = np.maximum(normalised[photo], claim)
    return changed, usable[photo][box].min() >= .5
