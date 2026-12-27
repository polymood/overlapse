"""Drawing a plan on the graphics card, tile by tile, at any size."""
from collections import OrderedDict

import cv2
import numpy as np

from ..photos import read_photo


class TileRenderer:
    def __init__(self, plan, gpu, original_photos=True, photos_in_memory=6):
        """original_photos: read the full-size files; otherwise draw from the working-size copies."""
        self.plan, self.gpu = plan, gpu
        self.original_photos, self.photos_in_memory = original_photos, photos_in_memory
        self._photos, self._maps = OrderedDict(), {}
        self._raised_rects = gpu.upload(np.array(plan.raised_rects or [(0, 0, 0, 0)], np.float32))

    def photos_in(self, x, y, width, height, scale):
        """Photos that show something in this part of the result."""
        return [i for i, piece in self.plan.pieces.items()
                if piece.x * scale < x + width and piece.right * scale > x
                and piece.y * scale < y + height and piece.bottom * scale > y]

    def draw(self, x, y, width, height, scale):
        """Weighted sum of all photos in linear light, as a GPU buffer of (blue, green, red, weight).
        Positions are in pixels of the result at `scale` times the working size."""
        i32, f32 = np.int32, np.float32
        sums = self.gpu.zeros(width * height * 16)
        for i in self.photos_in(x, y, width, height, scale):
            piece = self.plan.pieces[i]
            photo, (source, correction) = self._photo(i), self._maps_of(i)
            photo_scale = self.plan.frames[i].shrink if self.original_photos else 1
            piece_height, piece_width = piece.share.shape
            self.gpu.run("add_photo", (width, height), photo, source, correction,
                         i32(piece.x), i32(piece.y), i32(piece_width), i32(piece_height), f32(scale), f32(photo_scale),
                         i32(x), i32(y), i32(width), self._raised_rects, i32(len(self.plan.raised_rects)), sums)
            self.gpu.queue.flush()
        return sums

    def _maps_of(self, i):
        if i not in self._maps:
            piece = self.plan.pieces[i]
            correction = np.dstack([piece.light, piece.weight]).astype(np.float32)
            self._maps[i] = self.gpu.upload(piece.source), self.gpu.upload(correction)
        return self._maps[i]

    def _photo(self, i):
        """The photo as a GPU image; the last few used stay loaded."""
        if i not in self._photos:
            frame = self.plan.frames[i]
            image = read_photo(frame.photo.path, 1, frame.photo.turn) if self.original_photos else frame.image
            self._photos[i] = self.gpu.colour_image(cv2.cvtColor(image, cv2.COLOR_BGR2BGRA))
        self._photos.move_to_end(i)
        while len(self._photos) > self.photos_in_memory:
            self._photos.popitem(last=False)
        return self._photos[i]
