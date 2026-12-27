"""Small shifts that remain after alignment: parts that stand up from the surface, slightly bent paper.

Where two photos overlap, dense optical flow measures how far their details lie apart. Both photos then give way,
each in proportion to the other's share, so they meet in the middle.
"""
import cv2
import numpy as np

LARGEST_SHIFT = 6           # px; flow beyond this is a mistake
SMOOTHNESS = 22             # px over which the shift is averaged


def correct_small_shifts(plan, pool):
    """Adjusts `source` of all pieces."""
    pictures = dict(zip(plan.pieces, pool.map(plan.appearance, plan.pieces)))
    overlaps = plan.overlaps()
    shifts = {i: np.zeros(piece.share.shape + (2,), np.float32) for i, piece in plan.pieces.items()}
    for overlap, flow in zip(overlaps, pool.map(lambda o: _measure(plan, pictures, o), overlaps)):
        i, j = overlap.first, overlap.second
        first_share = plan.pieces[i].share[overlap.first_area][..., None]
        second_share = plan.pieces[j].share[overlap.second_area][..., None]
        shifts[i][overlap.first_area] -= flow * second_share
        shifts[j][overlap.second_area] += flow * first_share
    list(pool.map(lambda i: _move_source(plan.pieces[i].source, shifts[i]), plan.pieces))


def _measure(plan, pictures, overlap):
    """Smooth shift (h, w, 2) that takes the first photo's details to the second's."""
    first = _local_contrast(pictures[overlap.first][overlap.first_area])
    second = _local_contrast(pictures[overlap.second][overlap.second_area])
    height, width = first.shape
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(first, second, None)

    # Trust the flow where there is texture and where it really makes the photos agree
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    moved = cv2.remap(second, (flow[..., 0] + x).astype(np.float32), (flow[..., 1] + y).astype(np.float32), cv2.INTER_LINEAR)
    mismatch = cv2.GaussianBlur(abs(moved.astype(np.float32) - first), (0, 0), 3)
    texture = cv2.GaussianBlur(abs(cv2.Laplacian(first, cv2.CV_32F)), (0, 0), 3)
    trust = (texture / (5 + mismatch) * (np.linalg.norm(flow, axis=2) < LARGEST_SHIFT)).astype(np.float32)

    # Raised areas move on their own, so nothing is averaged across their rim
    raised = plan.raised_alpha(np.arange(width) + overlap.x + .5, np.arange(height) + overlap.y + .5) > .5
    smooth = np.zeros_like(flow)
    for surface in (raised, ~raised):
        if surface.any():
            total = cv2.GaussianBlur(trust * surface, (0, 0), SMOOTHNESS) + 1e-3
            for axis in (0, 1):
                average = cv2.GaussianBlur(trust * surface * flow[..., axis], (0, 0), SMOOTHNESS) / total
                smooth[..., axis][surface] = average[surface]
    return smooth


def _local_contrast(picture):
    """Green channel with brightness and contrast evened out, 8 bit."""
    green = picture[..., 1].astype(np.float32)
    detail = green - cv2.GaussianBlur(green, (0, 0), 12)
    detail /= np.sqrt(cv2.GaussianBlur(detail * detail, (0, 0), 20)) + 3
    return np.clip(detail * 45 + 128, 0, 255).astype(np.uint8)


def _move_source(source, shift):
    """Shift the result by a few pixels: follow the slope of the source map, in place."""
    for surface in (np.s_[..., 0:2], np.s_[..., 2:4]):
        position = source[surface]
        slope_y, slope_x = np.gradient(position, axis=(0, 1))
        source[surface] = position + slope_x * shift[..., :1] + slope_y * shift[..., 1:]
