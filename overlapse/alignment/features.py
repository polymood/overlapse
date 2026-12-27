"""Distinctive details in every photo, and the shifts at which a photo repeats itself."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..progress import silent
from .background import subject_mask
from .frames import worker_pool


def detect_features(frames, background, tolerance=1.0, report=silent, limit=14000):
    """Fill in mask, points, descriptors, tree and repeats of every frame."""
    done = []

    def detect(frame):
        frame.mask = subject_mask(frame.image, background, tolerance)
        _find_details(frame, limit)
        frame.repeats = _find_repeats(frame) if len(frame.points) >= 200 else np.zeros((0, 2))
        done.append(frame)
        report(len(done) / len(frames), "Finding details")

    with worker_pool() as pool:
        list(pool.map(detect, frames))


def _find_details(frame, limit):
    """SIFT with RootSIFT scaling: the dot product of two descriptors then compares them well."""
    inner = cv2.erode(frame.mask, np.ones((25, 25)), borderValue=255)
    grey = cv2.createCLAHE(4, (12, 9)).apply(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY))
    keypoints, raw = cv2.SIFT_create(limit, contrastThreshold=.02).detectAndCompute(grey, inner)
    if raw is None or len(keypoints) < 50:
        frame.points, frame.descriptors = np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    else:
        frame.points = np.float32([k.pt for k in keypoints])
        root = np.sqrt(raw / (raw.sum(1, keepdims=True) + 1e-9))
        frame.descriptors = np.clip(root * 255 + .5, 0, 255).astype(np.uint8)
    frame.tree = cKDTree(frame.points) if len(frame.points) else None


def _find_repeats(frame, scale=4, limit=60):
    """Shifts at which the photo looks like itself, strongest first: peaks of its autocorrelation."""
    small = cv2.resize(frame.image[..., 1], None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)
    height, width = small.shape
    subject = cv2.resize(frame.mask, (width, height)) > 0
    pattern = np.clip(small - cv2.GaussianBlur(small, (0, 0), 6), -40, 40) * subject

    def autocorrelate(image):
        size = (2 * height, 2 * width)
        return np.fft.irfft2(np.abs(np.fft.rfft2(image, size)) ** 2, size)

    shared, energy = autocorrelate(subject.astype(np.float32)), autocorrelate(pattern)
    likeness = np.fft.fftshift(energy / np.maximum(shared, .12 * shared.flat[0]))
    likeness = likeness / (energy.flat[0] / shared.flat[0] + 1e-9)
    # A shift by more than half a photo leaves too little to compare
    likeness[:, :width // 2] = likeness[:, -width // 2:] = -1
    likeness[:height // 4] = likeness[-height // 4:] = -1

    highest_nearby = cv2.dilate(likeness.astype(np.float32), np.ones((9, 9))).astype(likeness.dtype)
    y, x = np.nonzero((likeness == highest_nearby) & (likeness > .25))
    shifts = np.c_[x - width, y - height] * float(scale)
    strength = likeness[y, x]
    apart = np.hypot(*shifts.T) > 50
    return shifts[apart][np.argsort(-strength[apart])][:limit]
