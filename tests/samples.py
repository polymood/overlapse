"""Draws test subjects and "photographs" them the way a handheld camera would, so that the right answer is known.

    python tests/samples.py FOLDER [NAME...]

makes one folder of photos per sample, plus the subject itself as NAME-truth.png.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PHOTO_SIZE = 1400, 1050
FLAT_FOCAL = 1500.0
PANORAMA_FOCAL = 1300.0
ANTIALIASED = cv2.LINE_AA

# "Alice's Adventures in Wonderland", Lewis Carroll, 1865
PAGE_TEXT = """Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do:
once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it, "and
what is the use of a book," thought Alice "without pictures or conversations?" So she was considering in her own mind (as
well as she could, for the hot day made her feel very sleepy and stupid), whether the pleasure of making a daisy-chain
would be worth the trouble of getting up and picking the daisies, when suddenly a White Rabbit with pink eyes ran close by
her. There was nothing so very remarkable in that; nor did Alice think it so very much out of the way to hear the Rabbit
say to itself, "Oh dear! Oh dear! I shall be late!" (when she thought it over afterwards, it occurred to her that she
ought to have wondered at this, but at the time it all seemed quite natural); but when the Rabbit actually took a watch
out of its waistcoat-pocket, and looked at it, and then hurried on, Alice started to her feet, for it flashed across her
mind that she had never before seen a rabbit with either a waistcoat-pocket, or a watch to take out of it, and burning
with curiosity, she ran across the field after it, and fortunately was just in time to see it pop down a large
rabbit-hole under the hedge. In another moment down went Alice after it, never once considering how in the world she was
to get out again. The rabbit-hole went straight on like a tunnel for some way, and then dipped suddenly down, so suddenly
that Alice had not a moment to think about stopping herself before she found herself falling down a very deep well."""


# ================================================================ subjects, as BGR pictures
def town_map(width=3600, height=2400):
    """Fills the photos to the rim: no table around it, no edges to find."""
    random = np.random.default_rng(1)
    paper, street, water = (214, 232, 240), (250, 252, 253), (214, 186, 142)
    roofs = [(120, 146, 205), (140, 170, 214), (118, 128, 176), (160, 180, 200), (106, 134, 188)]
    image = np.full((height, width, 3), paper, np.uint8)
    river_x = np.linspace(-100, width + 100, 60)
    river_y = height * .55 + 330 * np.sin(river_x / 620) + 90 * np.sin(river_x / 210)
    river = np.int32(np.c_[river_x, river_y])

    for y in range(0, height, 200):                             # blocks between the streets
        for x in range(0, width, 260):
            left, top = x + 18 + int(random.integers(0, 14)), y + 16 + int(random.integers(0, 12))
            if random.random() < .16:
                _draw_park(image, random, left, top, 222, 164)
            else:
                _draw_houses(image, random, left, top, 222, 164, roofs)
    for start, end in (((0, 300), (width, 1500)), ((500, height), (2300, 0)), ((2500, height), (3500, 0))):
        cv2.line(image, start, end, (150, 200, 235), 52, ANTIALIASED)
        cv2.line(image, start, end, street, 40, ANTIALIASED)
    cv2.polylines(image, [river], False, (180, 150, 108), 176, ANTIALIASED)
    cv2.polylines(image, [river], False, water, 164, ANTIALIASED)
    for k in range(6, 60, 9):                                   # bridges
        x, y = map(int, river[k])
        cv2.line(image, (x, y - 130), (x, y + 130), (120, 130, 140), 46, ANTIALIASED)
        cv2.line(image, (x, y - 130), (x, y + 130), street, 34, ANTIALIASED)
    names = ["Mill", "Station", "Church", "Orchard", "Harbour", "Garden", "Market", "Bridge", "School", "Castle"]
    for k in range(34):
        text = f"{names[k % 10]} {('Street', 'Lane', 'Square', 'Road')[k % 4]}"
        spot = int(random.integers(40, width - 420)), int(random.integers(60, height - 40))
        cv2.putText(image, text, spot, cv2.FONT_HERSHEY_SIMPLEX, 1.3, paper, 12, ANTIALIASED)
        cv2.putText(image, text, spot, cv2.FONT_HERSHEY_SIMPLEX, 1.3, (70, 60, 60), 3, ANTIALIASED)
    grain = (_clouds(height, width, random)[..., None] - .5) * 22
    return np.clip(cv2.GaussianBlur(image, (0, 0), .8) + grain, 0, 255).astype(np.uint8)


def _draw_park(image, random, x, y, width, height):
    cv2.rectangle(image, (x, y), (x + width, y + height), (160, 214, 184), -1)
    for _ in range(26):
        spot = x + int(random.integers(12, width - 12)), y + int(random.integers(12, height - 12))
        shade = int(random.integers(-22, 22))
        cv2.circle(image, spot, int(random.integers(6, 15)), (96 + shade, 160 + shade, 112 + shade), -1, ANTIALIASED)


def _draw_houses(image, random, x, y, width, height, roofs):
    cv2.rectangle(image, (x, y), (x + width, y + height), (198, 220, 230), -1)
    for row in range(2):
        left = x + 6
        while left < x + width - 24:
            wide, tall = int(random.integers(22, 58)), int(random.integers(34, 66))
            right = min(left + wide, x + width - 6)
            top = y + 6 if row == 0 else y + height - 6 - tall
            roof = np.array(roofs[random.integers(len(roofs))]) + random.integers(-14, 14)
            cv2.rectangle(image, (left, top), (right, top + tall), tuple(map(int, roof)), -1)
            cv2.line(image, (left, top + tall // 2), (right, top + tall // 2), tuple(map(int, roof - 28)), 2, ANTIALIASED)
            left = right + int(random.integers(3, 14))


def book_page(width=2400, height=3200):
    """A printed page on a wooden table: an object with straight edges, mostly white, lines that look alike."""
    random = np.random.default_rng(2)
    image = _wood(height, width, random)
    left, top, right, bottom = 200, 200, width - 201, height - 201
    cv2.rectangle(image, (left, top), (right, bottom), (238, 243, 246), -1)
    font, ink = cv2.FONT_HERSHEY_COMPLEX, (42, 36, 34)
    cv2.putText(image, "Down the Rabbit-Hole", (520, 440), font, 3.0, ink, 5, ANTIALIASED)
    cv2.line(image, (800, 520), (1600, 520), (90, 80, 160), 5, ANTIALIASED)
    words, x, y = PAGE_TEXT.split(), left + 130, 680
    while y < bottom - 200:
        for word in words:
            wide = cv2.getTextSize(word, font, 1.35, 2)[0][0]
            if x + wide > right - 130:
                x, y = left + 130, y + 74
                if y >= bottom - 200:
                    break
            cv2.putText(image, word, (x, y), font, 1.35, ink, 2, ANTIALIASED)
            x += wide + 26
    cv2.putText(image, "7", (width // 2 - 15, bottom - 90), font, 1.3, ink, 2, ANTIALIASED)
    return image


def _wood(height, width, random):
    """Table top: grain along the width."""
    grain = cv2.resize(random.random((height // 5, 9)).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    shade = grain * 26 + _clouds(height, width, random, 4) * 34
    return np.clip(np.dstack([48 + shade, 82 + shade, 126 + shade]), 0, 255).astype(np.uint8)


def hills(width=9000, height=3000):
    """A full circle of sky, hills, trees and houses. Across: the angle. Down: the tangent of the height."""
    random = np.random.default_rng(4)
    down = np.linspace(0, 1, height)[:, None, None]
    sky = np.array([205, 150, 92]) * (1 - down) + np.array([236, 226, 214]) * down
    clouds = _looping_clouds(height, width, random)[..., None] ** 3
    image = (sky * (1 - clouds) + 250 * clouds).astype(np.uint8)
    angle = np.arange(width) / width * 2 * np.pi
    greens = [(150, 142, 118), (104, 136, 104), (62, 112, 84)]
    for k, green in enumerate(greens):                          # from far to near; whole waves, so the ends meet
        ridge = 1450 + 170 * k + sum(random.uniform(20, 90) / waves * np.sin(waves * angle + random.uniform(0, 6))
                                     for waves in range(1, 14))
        land = np.arange(height)[:, None] > ridge[None]
        texture = (_looping_clouds(height, width, random, 7, .7)[..., None] - .5) * 60
        image[land] = np.clip(np.array(green) + texture, 0, 255)[land]
    walls = [(226, 236, 240), (196, 218, 232), (178, 200, 222), (206, 212, 214)]
    roofs = [(70, 84, 160), (62, 70, 124), (92, 102, 140), (84, 84, 92)]
    spots = sorted(((int(random.integers(1720, 2850)), int(random.integers(60, width - 160))) for _ in range(900)))
    for k, (y, x) in enumerate(spots):                          # nearer things are lower, larger and drawn later
        size = int(20 + (y - 1720) * .062)
        if k % 5:
            _draw_tree(image, random, x, y, size)
        else:
            _draw_house(image, x, y, size, walls[k % 4], roofs[k // 5 % 4])
    return image


def _draw_tree(image, random, x, y, size):
    shade = int(random.integers(-16, 20))
    cv2.line(image, (x, y), (x, y - size), (44, 62, 78), max(2, size // 8), ANTIALIASED)
    cv2.ellipse(image, (x, y - size), (size // 2, int(size * .7)), 0, 0, 360, (44 + shade, 88 + shade, 58 + shade), -1, ANTIALIASED)
    cv2.ellipse(image, (x - size // 8, y - int(size * 1.2)), (size // 4, size // 3), 0, 0, 360,
                (62 + shade, 114 + shade, 78 + shade), -1, ANTIALIASED)


def _draw_house(image, x, y, size, wall, roof):
    tall = int(size * .8)
    cv2.rectangle(image, (x, y - tall), (x + size, y), wall, -1)
    cv2.fillPoly(image, [np.array([[x - size // 8, y - tall], [x + size // 2, y - int(tall * 1.7)],
                                   [x + size + size // 8, y - tall]])], roof, ANTIALIASED)
    for left in (.18, .58):
        corner = x + int(size * left), y - int(tall * .72)
        cv2.rectangle(image, corner, (corner[0] + size // 5, corner[1] + size // 4), (96, 80, 66), -1)


def _looping_clouds(height, width, random, octaves=6, falloff=.55, fade=1200):
    """Clouds whose left and right ends meet."""
    texture = _clouds(height, width + fade, random, octaves, falloff)
    share = np.linspace(0, 1, fade, dtype=np.float32)
    texture[:, :fade] = texture[:, :fade] * share + texture[:, width:] * (1 - share)
    return texture[:, :width]


def _clouds(height, width, random, octaves=6, falloff=.55):
    """Soft random texture, 0..1."""
    texture, strength = np.zeros((height, width), np.float32), 1.0
    for k in range(octaves):
        cells = 3 * 2 ** k
        coarse = random.random((cells + 2, max(3, cells * width // height) + 2)).astype(np.float32)
        texture += strength * cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
        strength *= falloff
    return cv2.normalize(texture, None, 0, 1, cv2.NORM_MINMAX)


# ================================================================ cameras
def photograph_flat(subject, folder, rows, columns, seed, lying=()):
    """Handheld, camera moved along: small tilts, turns and changes of height. lying: photos stored on their side."""
    random = np.random.default_rng(seed)
    height, width = subject.shape[:2]
    photo_width, photo_height = PHOTO_SIZE
    lens = np.array([[FLAT_FOCAL, 0, photo_width / 2], [0, FLAT_FOCAL, photo_height / 2], [0, 0, 1]])
    down = np.linspace(photo_height / 2, height - photo_height / 2, rows) if rows > 1 else [height / 2]
    across = np.linspace(photo_width / 2, width - photo_width / 2, columns)
    views = []
    for y in down:
        for x in across:
            spot = np.array([x, y, 0]) + [*random.uniform(-15, 15, 2), 0]
            rotation = cv2.Rodrigues(random.uniform(-.05, .05, 3))[0]
            distance = np.array([0, 0, FLAT_FOCAL * random.uniform(.96, 1.04)])
            views.append(lens @ np.c_[rotation[:, :2], distance - rotation @ spot])

    def shoot(number):
        photo = cv2.warpPerspective(subject, views[number], PHOTO_SIZE, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        photo = _expose(photo, np.random.default_rng(seed + number + 1))
        _save(folder, number, np.rot90(photo, number % 4) if number in lying else photo)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(shoot, range(len(views))))


def photograph_panorama(subject, folder, directions):
    """Handheld, turning on the spot. directions: degrees. Writes the true ones to directions.txt."""
    random = np.random.default_rng(0)
    height, circle = subject.shape[:2]
    photo_width, photo_height = PHOTO_SIZE
    x, y = np.meshgrid(np.arange(photo_width) - photo_width / 2, np.arange(photo_height) - photo_height / 2)
    rays = np.stack([x / PANORAMA_FOCAL, y / PANORAMA_FOCAL, np.ones_like(x)], -1)
    true_directions = []
    for number, direction in enumerate(np.radians(directions)):
        shake = cv2.Rodrigues(np.array([*random.uniform(-.03, .03, 2), random.uniform(-.02, .02)]))[0]
        rotation = shake @ cv2.Rodrigues(np.array([0, direction, 0.0]))[0].T
        true_directions.append(np.degrees(np.arctan2(rotation[2, 0], rotation[2, 2])))
        right, down, ahead = np.moveaxis(rays @ rotation, -1, 0)
        column = np.arctan2(right, ahead) % (2 * np.pi) * circle / (2 * np.pi)
        row = down / np.hypot(right, ahead) * circle / (2 * np.pi) + height / 2
        photo = cv2.remap(subject, column.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        _save(folder, number, _expose(photo, random))
    np.savetxt(folder / "directions.txt", true_directions)


def _expose(image, random):
    """Darker corners, a different exposure per photo, noise."""
    height, width = image.shape[:2]
    y, x = np.mgrid[-1:1:height * 1j, -1:1:width * 1j]
    corners = (1 - .12 * (x * x + y * y))[..., None]
    image = image * corners * random.uniform(.88, 1.1) + random.normal(0, 2, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def _save(folder, number, photo):
    cv2.imwrite(str(folder / f"{number + 1:02d}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])


# ================================================================ samples
SAMPLES = {
    "map": (town_map, lambda subject, folder: photograph_flat(subject, folder, 3, 4, seed=1, lying=(1, 2, 6, 7))),
    "page": (book_page, lambda subject, folder: photograph_flat(subject, folder, 4, 3, seed=2)),
    "panorama": (hills, lambda subject, folder: photograph_panorama(subject, folder, np.arange(0, 360, 24))),
    "panorama-half": (hills, lambda subject, folder: photograph_panorama(subject, folder, np.arange(30, 191, 22))),
}


def make_sample(name, parent):
    """Returns (the subject, folder with its photos)."""
    draw, photograph = SAMPLES[name]
    folder = Path(parent) / name
    folder.mkdir(parents=True, exist_ok=True)
    subject = draw()
    photograph(subject, folder)
    return subject, folder


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for sample in sys.argv[2:] or SAMPLES:
        truth, photo_folder = make_sample(sample, sys.argv[1])
        cv2.imwrite(str(photo_folder.parent / f"{sample}-truth.png"), truth)
        print(photo_folder, len(list(photo_folder.glob("*.jpg"))), "photos")
