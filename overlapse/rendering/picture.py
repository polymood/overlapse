"""The stitched picture: a plan that can be developed with any colour settings, at working size or full size."""
import cv2
import numpy as np

from ..progress import silent
from .cutouts import alpha_tile, kept_area
from .tiles import TileRenderer
from .tone import colour_factors, guess_light_colour, make_tone_maps

TILE = 2048
TILE_RIM = 24               # px drawn extra around a tile, for filters that look at their surroundings


class Picture:
    def __init__(self, plan, gpu, natural):
        """natural: whether automatic colour leaves the picture as photographed."""
        self.plan, self.gpu, self.natural = plan, gpu, natural
        renderer = TileRenderer(plan, gpu, original_photos=False, photos_in_memory=8)
        self._sums = renderer.draw(0, 0, plan.width, plan.height, 1.0)
        sums = gpu.download(self._sums, (plan.height, plan.width, 4), np.float32)
        self.linear = sums[..., :3] / np.maximum(sums[..., 3:], 1e-3)       # working size, linear light
        self.light_colour = guess_light_colour(self.linear, plan.covered)
        self.shape = self._without_gaps() if plan.covered.min() == 0 else None
        self._maps = self._maps_made_for = None

    def _without_gaps(self):
        return cv2.erode(self.plan.covered, np.ones((9, 9))) * 255

    def cut_to(self, shape):
        """Keep only what is inside this mask."""
        self.shape = shape if self.shape is None else np.minimum(self.shape, shape)

    @property
    def scale(self):
        """Full size / working size."""
        return float(max(frame.shrink for frame in self.plan.frames))

    @property
    def full_size(self):
        return int(round(self.plan.width * self.scale)), int(round(self.plan.height * self.scale))

    def area(self, cuts):
        """(left, top, right, bottom) of the full-size result that is exported."""
        return kept_area(cuts, *self.full_size, self.scale)

    # ---- drawing
    def preview(self, tone, holes, cuts=()):
        """RGBA at working size."""
        plan = self.plan
        self._update_maps(tone)
        image = self._develop(self._sums, 0, 0, plan.width, plan.height, 1.0, tone, sharpen=0.0)
        return self._with_alpha(image, holes, 0, 0, 1.0, cuts)

    def render_full(self, tone, holes, report=silent, cuts=()):
        """RGBA at full size, from the original photos. Only the area that is left by the cuts."""
        self._update_maps(tone)
        left, top, right, bottom = self.area(cuts)
        width, height = right - left, bottom - top
        lying = width >= height                     # walk along the longer side, so each photo is loaded once
        tiles = [(x, y) for x in range(0, width, TILE) for y in range(0, height, TILE)]
        if not lying:
            tiles.sort(key=lambda tile: tile[::-1])
        renderer = TileRenderer(self.plan, self.gpu)
        renderer.photos_in_memory = self._photos_to_keep(renderer, lying)
        image = np.empty((height, width, 4), np.uint8)
        for k, (x, y) in enumerate(tiles):
            w, h = min(TILE, width - x), min(TILE, height - y)
            tile = self.full_tile(renderer, left + x, top + y, w, h, tone)
            image[y:y + h, x:x + w] = self._with_alpha(tile, holes, left + x, top + y, self.scale, cuts)
            report((k + 1) / len(tiles), "Rendering full size")
        return image

    def full_tile(self, renderer, x, y, width, height, tone, rim=TILE_RIM):
        """Part of the full-size result, without cut-outs."""
        full_width, full_height = self.full_size
        # Colour is cleaned in 2x2 blocks: start on even pixels so that all tiles agree
        left, top = max(0, x - rim) // 2 * 2, max(0, y - rim) // 2 * 2
        right, bottom = min(full_width, x + width + rim), min(full_height, y + height + rim)
        sums = renderer.draw(left, top, right - left, bottom - top, self.scale)
        image = self._develop(sums, left, top, right - left, bottom - top, self.scale, tone, tone.sharpen)
        return image[y - top:y - top + height, x - left:x - left + width]

    def _photos_to_keep(self, renderer, lying):
        """As many photos as one row or column of tiles needs, if they fit in half the card's memory."""
        width, height = self.full_size
        if lying:
            rows = [(x, 0, TILE, height) for x in range(0, width, TILE)]
        else:
            rows = [(0, y, width, TILE) for y in range(0, height, TILE)]
        needed = max(4, max(len(renderer.photos_in(*row, self.scale)) for row in rows))
        largest = max(f.photo.width * f.photo.height * 4 for f in self.plan.frames)
        return min(needed, max(3, int(self.gpu.device.global_mem_size * .5 / largest)))

    def _with_alpha(self, image, holes, x, y, scale, cuts):
        height, width = image.shape[:2]
        image[..., 3] = (alpha_tile(self.shape, holes, x, y, width, height, scale, cuts) * 255 + .5).astype(np.uint8)
        return image

    # ---- colour
    def neutral_at(self, x, y):
        """Colour around a working-size pixel, for use as `Tone.neutral`."""
        around = np.s_[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        colour = (self.linear[around] - self._maps.offset[around]) * self._maps.gain[around]
        return [float(v) for v in np.maximum(np.median(colour.reshape(-1, 3), 0), 1e-4)]

    def _update_maps(self, tone):
        """The maps depend on a few settings only; the rest is applied on the graphics card."""
        settings = tone.style, tone.glare, tone.even
        if self._maps_made_for == settings:
            return
        self._maps = make_tone_maps(self.linear, self.plan.covered, tone, self.plan.raised_rects,
                                    self.light_colour, self.natural)
        self._offset, self._gain = (self.gpu.upload(np.dstack([m, np.zeros(m.shape[:2], np.float32)]))
                                    for m in (self._maps.offset, self._maps.gain))
        self._maps_made_for = settings

    def _develop(self, sums, x, y, width, height, scale, tone, sharpen):
        """Linear light on the graphics card -> finished RGBA in memory."""
        gpu, i32, f32 = self.gpu, np.int32, np.float32
        size = width, height
        factors = np.array([*colour_factors(tone, self._maps.base), 0], f32)
        knee = 1.0 if self._maps.style == "natural" else .7         # where highlights start to be rolled off

        luma_chroma = gpu.empty(width * height * 16)
        gpu.run("grade", size, sums, i32(width), i32(x), i32(y), f32(scale), self._offset, self._gain,
                i32(self.plan.width), i32(self.plan.height), factors, f32(knee), f32(tone.shadows), f32(tone.contrast),
                f32(tone.saturation), luma_chroma)

        half = half_width, half_height = (width + 1) // 2, (height + 1) // 2
        chroma, clean_chroma = (gpu.empty(half_width * half_height * 8) for _ in range(2))
        if tone.denoise:
            gpu.run("chroma_half", half, luma_chroma, i32(width), i32(height), chroma, i32(half_width))
            gpu.run("median5", half, chroma, i32(half_width), i32(half_height), clean_chroma)

        across, blurred = (gpu.empty(width * height * 8) for _ in range(2))
        gpu.run("blur_luma_across", size, luma_chroma, i32(width), f32(.9), f32(3.5), across)
        gpu.run("blur_luma_down", size, across, i32(width), i32(height), f32(.9), f32(3.5), blurred)

        out = gpu.empty(width * height * 4)
        gpu.run("finish", size, luma_chroma, i32(width), i32(height), clean_chroma, i32(half_width), i32(half_height),
                blurred, f32(sharpen), i32(tone.denoise), out)
        return gpu.download(out, (height, width, 4), np.uint8)
