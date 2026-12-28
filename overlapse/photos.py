"""Finding, unpacking and reading photo files."""
import hashlib
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PICTURE_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
HEADER_BYTES = 131072

REDUCED_READ = {
    1: cv2.IMREAD_COLOR,
    2: cv2.IMREAD_REDUCED_COLOR_2,
    4: cv2.IMREAD_REDUCED_COLOR_4,
    8: cv2.IMREAD_REDUCED_COLOR_8,
}


@dataclass
class Photo:
    path: str
    width: int              # full size, after EXIF rotation and `turn`
    height: int
    focal_35mm: float       # 35 mm equivalent focal length, 0 if unknown
    turn: int = 0           # quarter turns clockwise asked for by the user


def find_photos(paths):
    """All pictures in the given files, folders and ZIPs, without duplicates."""
    found = []
    for path in map(Path, paths):
        kind = path.suffix.lower()
        if path.is_dir():
            inside = sorted(path.iterdir())
            pictures = [p for p in inside if p.suffix.lower() in PICTURE_TYPES]
            found += pictures or find_photos([p for p in inside if p.suffix.lower() == ".zip"])
        elif kind == ".zip":
            found += find_photos([_unzip(path)])
        elif kind in PICTURE_TYPES:
            found.append(path)
    return list(dict.fromkeys(found))


def _unzip(archive):
    """Unpack only the pictures, by bare name, into a cache folder tied to the archive's identity."""
    stat = archive.stat()
    key = hashlib.sha1(f"{archive.resolve()}{stat.st_size}{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    folder = Path(tempfile.gettempdir()) / f"overlapse-{key}"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as content:
        for member in content.infolist():
            name = Path(member.filename).name
            if member.is_dir() or name.startswith(".") or Path(name).suffix.lower() not in PICTURE_TYPES:
                continue
            target = folder / name
            if not target.exists() or target.stat().st_size != member.file_size:
                target.write_bytes(content.read(member))
    return folder


def read_photo(path, shrink=1, turn=0):
    """Read a photo as BGR, shrunk by 1, 2, 4 or 8 and turned clockwise by quarter turns."""
    image = cv2.imread(str(path), REDUCED_READ[shrink])
    if image is None:
        raise ValueError(f"Cannot read {Path(path).name}")
    return np.ascontiguousarray(np.rot90(image, -turn)) if turn % 4 else image


def save_picture(path, picture):
    """Write a BGR picture as PNG, quickly rather than small."""
    path.parent.mkdir(parents=True, exist_ok=True)
    worked, data = cv2.imencode(".png", picture, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not worked:
        raise OSError("The picture could not be encoded.")
    path.write_bytes(data)


def work_shrink(width, height):
    """Whole-number shrink that puts the long side near 2048 px, the size alignment works at."""
    longest = max(width, height)
    return next((s for s in (1, 2, 4) if longest / s <= 2900), 8)


def photo_info(path, turn=0):
    """Size and lens of a photo, without decoding all of it."""
    with open(path, "rb") as file:
        header = file.read(HEADER_BYTES)
    thumb_height, thumb_width = read_photo(path, 8).shape[:2]
    width, height = _jpeg_size(header) or read_photo(path).shape[1::-1]
    if width != height and (width > height) != (thumb_width > thumb_height):
        width, height = height, width               # EXIF says the picture is turned
    if turn % 2:
        width, height = height, width
    return Photo(str(path), width, height, _exif_focal_35mm(header), turn % 4)


def _jpeg_size(data):
    """(width, height) from the JPEG frame header, or None."""
    if data[:2] != b"\xff\xd8":
        return None
    at = 2
    while at + 9 < len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(data[at + 7:at + 9], "big"), int.from_bytes(data[at + 5:at + 7], "big")
        at += 2 + int.from_bytes(data[at + 2:at + 4], "big")
    return None


def _exif_focal_35mm(data):
    """FocalLengthIn35mmFilm from a JPEG header, 0 if missing."""
    exif_ifd_pointer, focal_35mm_tag = 0x8769, 0xA405
    start = data.find(b"Exif\0\0", 0, 65536)
    if start < 0:
        return 0.0
    tiff = data[start + 6:]
    order = "little" if tiff[:2] == b"II" else "big"

    def number(at, size):
        return int.from_bytes(tiff[at:at + size], order)

    def tag_positions(at):
        count = min(number(at, 2), 200)
        return {number(at + 2 + 12 * k, 2): at + 2 + 12 * k for k in range(count)}

    main = tag_positions(number(4, 4))
    if exif_ifd_pointer not in main:
        return 0.0
    details = tag_positions(number(main[exif_ifd_pointer] + 8, 4))
    return float(number(details[focal_35mm_tag] + 8, 2)) if focal_35mm_tag in details else 0.0
