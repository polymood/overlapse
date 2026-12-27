"""Photos at the size alignment works with."""
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import numpy as np

from ..photos import Photo, photo_info, read_photo, work_shrink
from ..progress import silent

WORKERS = max(2, min(12, (os.cpu_count() or 4) // 2))
FULL_FRAME_DIAGONAL_MM = 43.267
UNKNOWN_LENS_MM = 28.0


@contextmanager
def worker_pool():
    """Worker threads, with OpenCV's own threading off: the two together fight and run several times slower."""
    before = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            yield pool
    finally:
        cv2.setNumThreads(before)


@dataclass
class Frame:
    photo: Photo
    image: np.ndarray                   # BGR at working size
    shrink: int                         # full size / working size
    focal: float                        # focal length in working pixels, from EXIF
    mask: np.ndarray = None             # 255 on the subject, 0 on the background
    points: np.ndarray = None           # (n, 2) positions of distinctive details
    descriptors: np.ndarray = None      # (n, 128) what each detail looks like
    tree: object = None                 # position lookup over `points`
    repeats: np.ndarray = None          # (k, 2) shifts at which the photo looks like itself

    @property
    def centre(self):
        return np.array([self.image.shape[1] / 2, self.image.shape[0] / 2])

    @property
    def longest(self):
        return max(self.image.shape[:2])

    def lens_matrix(self, zoom=1.0):
        """Pinhole matrix: viewing direction -> pixel."""
        x, y = self.centre
        return np.array([[self.focal * zoom, 0, x], [0, self.focal * zoom, y], [0, 0, 1]])


def load_frames(paths, report=silent, turns=None):
    """Read photos in parallel. turns: quarter turns per path."""
    turns, done = turns or {}, []

    def load(path):
        photo = photo_info(path, turns.get(str(path), 0))
        shrink = work_shrink(photo.width, photo.height)
        image = read_photo(path, shrink, photo.turn)
        diagonal = float(np.hypot(*image.shape[:2]))
        done.append(path)
        report(len(done) / len(paths), "Reading photos")
        return Frame(photo, image, shrink, (photo.focal_35mm or UNKNOWN_LENS_MM) / FULL_FRAME_DIAGONAL_MM * diagonal)

    with worker_pool() as pool:
        return list(pool.map(load, paths))


def smaller_frame(frame, longest):
    """Small stand-in for a frame, for the rough stitch."""
    scale = min(1.0, longest / frame.longest)
    image = cv2.resize(frame.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return Frame(frame.photo, image, frame.shrink, frame.focal * image.shape[1] / frame.image.shape[1])
