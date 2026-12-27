"""Writing the result to files."""
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .progress import silent

LARGEST_JPEG_SIDE = 65500


@dataclass
class ExportOptions:
    folder: str = ""
    name: str = "stitched"
    colour: list = field(default_factory=lambda: [238, 238, 238])       # RGB behind the picture
    solid: bool = True              # JPG on a plain colour
    transparent: bool = True        # PNG with the background removed
    full: bool = True
    small: bool = True
    small_width: int = 8480
    margin: float = 1.8             # border on plain colour, % of the width
    quality: int = 95


@dataclass
class ExportFile:
    path: Path
    width: int                      # of the picture itself
    height: int
    border: int                     # px added all round
    transparent: bool

    @property
    def size(self):
        return self.width + 2 * self.border, self.height + 2 * self.border


def planned_files(options, full_size):
    """What `write_files` would write."""
    full_width, full_height = full_size
    small_width = min(options.small_width, full_width)
    sizes = []
    if options.full:
        sizes.append(("full", full_width, full_height))
    if options.small:
        sizes.append(("small", small_width, max(1, round(full_height * small_width / full_width))))
    files, folder = [], Path(options.folder)
    for tag, width, height in sizes:
        if options.solid:
            border = int(width * options.margin / 100)
            files.append(ExportFile(folder / f"{options.name}-{tag}.jpg", width, height, border, False))
        if options.transparent:
            files.append(ExportFile(folder / f"{options.name}-{tag}-transparent.png", width, height, 0, True))
    return files


def write_files(image, options, report=silent):
    """Write a full-size RGBA picture in every wanted form. Returns the paths."""
    files = planned_files(options, image.shape[1::-1])
    Path(options.folder).mkdir(parents=True, exist_ok=True)
    image[image[..., 3] == 0] = 0                       # leave nothing hidden under the cut-outs
    for k, file in enumerate(files):
        report(k / len(files), f"Writing {file.path.name}")
        if image.shape[1] != file.width:                # full size comes first, so the large copy can go
            image = shrink(image, file.width)
        if file.transparent:
            write_png(file.path, image)
        else:
            write_jpg(file.path, on_plain_colour(image, options.colour, file.border), options.quality)
    return [file.path for file in files]


def shrink(rgba, width):
    """Area average, with colour weighted by coverage so that cut edges stay clean."""
    if width >= rgba.shape[1]:
        return rgba
    size = width, max(1, round(rgba.shape[0] * width / rgba.shape[1]))
    if rgba[..., 3].min() == 255:
        return cv2.resize(rgba, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(rgba[..., 3], size, interpolation=cv2.INTER_AREA)
    visible = rgba.copy()
    visible[rgba[..., 3] == 0] = 0
    colour = cv2.resize(visible[..., :3], size, interpolation=cv2.INTER_AREA).astype(np.float32)
    colour /= np.maximum(alpha[..., None] / 255.0, 1 / 255)
    return np.dstack([np.clip(colour + .5, 0, 255).astype(np.uint8) * (alpha[..., None] > 0), alpha])


def on_plain_colour(rgba, colour, border):
    """RGBA -> BGR on a plain colour, with a border."""
    height, width = rgba.shape[:2]
    behind = np.array(colour[::-1], np.float32)
    out = np.empty((height + 2 * border, width + 2 * border, 3), np.uint8)
    out[:] = np.uint8(colour[::-1])

    def blend(y):
        rows = rgba[y:y + 256].astype(np.float32)
        alpha = rows[..., 3:] / 255
        blended = rows[..., 2::-1] * alpha + behind * (1 - alpha)
        out[border + y:border + y + len(rows), border:border + width] = (blended + .5).astype(np.uint8)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(blend, range(0, height, 256)))
    return out


def write_jpg(path, bgr, quality=95):
    if max(bgr.shape[:2]) > LARGEST_JPEG_SIDE:
        raise ValueError(f"JPEG cannot hold more than {LARGEST_JPEG_SIDE} pixels a side. Choose PNG or a smaller size.")
    unfinished = f"{path}.part.jpg"
    settings = [cv2.IMWRITE_JPEG_QUALITY, quality,
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    if not cv2.imwrite(unfinished, bgr, settings):
        raise OSError(f"Could not write {path}")
    os.replace(unfinished, path)


def write_png(path, image, workers=None):
    """PNG packed by many threads: blocks of rows are compressed separately and joined into one stream."""
    height, width, channels = image.shape
    rows_per_block = max(1, int(2 ** 22 / (width * channels)))
    workers = workers or min(16, os.cpu_count() or 4)

    def pack(y):
        block = image[y:y + rows_per_block]
        difference = np.empty_like(block)               # PNG filter 2: difference to the row above
        difference[1:] = block[1:] - block[:-1]
        difference[0] = block[0] - image[y - 1] if y else block[0]
        raw = np.empty((len(block), width * channels + 1), np.uint8)
        raw[:, 0] = 2
        raw[:, 1:] = difference.reshape(len(block), -1)
        packer = zlib.compressobj(4, zlib.DEFLATED, -15, 9)
        last = y + rows_per_block >= height
        return raw, packer.compress(raw) + packer.flush(zlib.Z_FINISH if last else zlib.Z_FULL_FLUSH)

    unfinished = Path(f"{path}.part")
    with open(unfinished, "wb") as file, ThreadPoolExecutor(workers) as pool:
        file.write(b"\x89PNG\r\n\x1a\n")
        colour_type = {3: 2, 4: 6}[channels]
        _write_chunk(file, b"IHDR", struct.pack(">IIBBBBB", width, height, 8, colour_type, 0, 0, 0))
        _write_chunk(file, b"sRGB", b"\0")
        starts, checksum, stream_header = range(0, height, rows_per_block), 1, b"\x78\x01"
        for k in range(0, len(starts), workers * 2):    # limited batches keep memory use flat
            for raw, packed in pool.map(pack, starts[k:k + workers * 2]):
                checksum = zlib.adler32(raw, checksum)
                _write_chunk(file, b"IDAT", stream_header, packed)
                stream_header = b""
        _write_chunk(file, b"IDAT", struct.pack(">I", checksum))
        _write_chunk(file, b"IEND")
    os.replace(unfinished, path)


def _write_chunk(file, kind, *parts):
    file.write(struct.pack(">I", sum(map(len, parts))) + kind)
    checksum = zlib.crc32(kind)
    for part in parts:
        file.write(part)
        checksum = zlib.crc32(part, checksum)
    file.write(struct.pack(">I", checksum))
