"""Colour: glare removal, evening out the light, white balance.

Slowly changing maps are made on the processor at working size. The graphics card then applies them to every pixel
as (light - offset) * gain, so sliders respond at once. Everything here is linear light in blue, green, red order.
"""
from dataclasses import dataclass

import cv2
import numpy as np

STYLES = ("auto", "natural", "object", "lights")


@dataclass
class Tone:
    """What the user can set."""
    style: str = "auto"
    glare: float = 1.0              # 0..1.5   grey veil taken off dark areas
    even: float = 1.0               # 0..1.5   evens out light and colour across the picture
    exposure: float = 0.0           # stops
    warmth: float = 0.0             # -1..1
    tint: float = 0.0               # -1..1    green .. magenta
    neutral: list | None = None     # colour that should be grey, picked by the user
    contrast: float = 0.0
    shadows: float = 0.0
    saturation: float = 1.0
    sharpen: float = 0.35
    denoise: bool = True


@dataclass
class ToneMaps:
    style: str
    offset: np.ndarray              # (h, w, 3)
    gain: np.ndarray                # (h, w, 3)
    base: np.ndarray                # (3,) white balance and brightness for the whole picture


def make_tone_maps(picture, covered, tone, raised_rects, light, natural):
    """light:   colour of the light, from `guess_light_colour`
    natural: what "auto" means for pictures without a single object"""
    style = tone.style
    if style == "auto":
        style = "natural" if natural else _guess_style(picture)
    if style == "natural":          # as photographed; only the sliders change anything
        return ToneMaps(style, np.zeros_like(picture), np.ones_like(picture), np.ones(3, np.float32))
    if style == "lights":
        return _maps_for_lights(picture, tone)
    return _maps_for_object(picture, covered, tone, raised_rects, light)


def colour_factors(tone, base):
    """The three factors for the whole picture: base, picked grey, warmth, tint and brightness together."""
    factors = base.copy()
    if tone.neutral is not None:
        neutral = np.maximum(np.asarray(tone.neutral, np.float32), 1e-4)
        brightness = float(base @ np.float32([.114, .587, .299]))
        factors = brightness * (neutral[1] / neutral)
    shift = np.float32([1 - .35 * tone.warmth, 1 - .25 * tone.tint, 1 + .35 * tone.warmth])
    shift /= float(shift @ np.float32([.072, .715, .213]))          # changes colour, not brightness
    return (factors * shift * 2.0 ** tone.exposure).astype(np.float32)


def guess_light_colour(picture, covered):
    """Colour of the light, from the brightest things whose colour a lamp or daylight could have.
    Green or purple surfaces are ruled out: real light runs along the blue-orange line."""
    pixels = picture[::3, ::3][covered[::3, ::3] > 0]
    ratios = np.log(pixels[:, [0, 2]] / pixels[:, 1:2].clip(1e-4) + 1e-4)       # blue and red against green
    possible = (abs(ratios.sum(1)) < .25) & (abs(ratios[:, 1]) < .6) & (pixels.max(1) < .97)
    pixels, ratios = pixels[possible], ratios[possible]
    if len(pixels) < 200:
        return np.ones(3, np.float32)
    brightest = pixels[:, 1] > np.percentile(pixels[:, 1], 80)
    blue, red = np.exp(np.median(ratios[brightest], 0))
    return np.float32([blue, 1, red])


# ---------------------------------------------------------------- an ordinary object
def _maps_for_object(picture, covered, tone, raised_rects, light):
    veil = _glare(picture, light)[..., None] * light * tone.glare
    clear = picture - veil

    slow = _wide_blur(np.minimum(clear[..., 1], .25), 170).clip(1e-3) ** (.5 * tone.even)
    gain = np.clip(1 / (slow / np.median(slow)), .6, 1.7)[..., None]
    drift = _colour_drift(clear, raised_rects)
    if drift is not None:
        gain = gain * np.exp(-.42 * tone.even * drift)

    green = (clear * gain / light)[..., 1][covered > 0][::11]
    base = np.float32(1.1 / max(np.percentile(green, 99.5), .05)) / light
    offset, gain = (np.broadcast_to(m, picture.shape).astype(np.float32) for m in (veil, gain))
    return ToneMaps("object", offset, gain, base)


def _glare(picture, light, step=40, reach=90):
    """Strength of the grey veil. The darkest things nearby should be black; what light they show is glare."""
    height, width = picture.shape[:2]
    smooth = cv2.GaussianBlur(picture, (0, 0), 1.5)

    def darkest(x, y):
        around = smooth[max(0, y - reach):y + reach, max(0, x - reach):x + reach]
        return np.percentile(around.reshape(-1, 3)[::23], 4, axis=0)

    grid = np.array([[darkest(x, y) for x in range(step // 2, max(width, step // 2 + 1), step)]
                     for y in range(step // 2, max(height, step // 2 + 1), step)], np.float32)
    grid = cv2.GaussianBlur(grid, (0, 0), 3.5, borderType=cv2.BORDER_REFLECT)
    dark = np.maximum(cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC) - .007, 0)
    # Glare has the colour of the light. Taking more than the weakest channel holds would eat the object's own colour
    return np.minimum(dark.mean(2) * .85, (dark / light).min(2) * .95)


def _colour_drift(picture, raised_rects):
    """Slow colour change from top to bottom, one curve for the whole width, raised areas left out.
    (h, 1, 3) logarithms, or None if there is too little to go by."""
    height, width = picture.shape[:2]
    counted = np.ones(width, bool)
    for left, right, _, _ in raised_rects:
        counted[int(max(left, 0)):int(right)] = False
    if counted.sum() <= .2 * width:
        return None
    sigma = height / 12.7
    typical = np.log(np.maximum(np.median(picture[:, counted][:, ::3], 1), 0) + .006)[:, None].astype(np.float32)
    typical = cv2.GaussianBlur(typical, (1, int(6 * sigma) | 1), sigmaX=.01, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    typical = typical - typical[..., 1:2]           # against green
    return typical - typical.mean(0, keepdims=True)


# ---------------------------------------------------------------- a dark panel with many lights
def _maps_for_lights(picture, tone):
    """Brings all lights to the same level and colour and the panel between them to black."""
    parts, cores, panel = _bright_parts(picture)
    offset = _average_within(picture, panel, 24)
    level = _average_within(np.maximum(picture - offset, 0), cores, 110)
    typical = np.median(level[cores], 0) if cores.any() else np.array([.2, .3, .35], np.float32)
    evened = typical / np.maximum(level, .15 * typical)
    gain = np.minimum(np.exp(np.log(evened) * min(tone.even, 1.25)), 4)

    lit = np.array([.41, .57, .64], np.float32)                 # what a light should look like
    black = np.array([.0165, .0155, .0148], np.float32)         # and the panel
    base = np.float32(lit[1] / typical[1]) * (lit / lit[1] * typical[1] / typical)
    strength = min(tone.glare, 1)
    offset = offset * strength - black / (gain * base) * strength
    return ToneMaps("lights", offset.astype(np.float32), gain.astype(np.float32), base.astype(np.float32))


def _guess_style(picture):
    """"lights" needs many bright parts that are all alike; anything else is an ordinary object."""
    parts, _, _ = _bright_parts(picture)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(parts)
    if count < 60 or parts.mean() < .04:
        return "object"
    small, large = np.percentile(stats[1:, cv2.CC_STAT_AREA], [10, 90])
    if large > 2.5 * small:
        return "object"
    labels = labels.ravel()
    sums = np.stack([np.bincount(labels, picture[..., k].ravel(), count)[1:] for k in range(3)], 1) + 1e-6
    ratios = np.log(sums[:, [0, 2]] / sums[:, 1:2])             # colour of each part
    alike = np.median(abs(ratios - np.median(ratios, 0))) < .15
    return "lights" if alike else "object"


def _bright_parts(picture):
    """(bright parts, their cores, bare panel between them)."""
    green = picture[..., 1]
    small = cv2.resize(green, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    height, width = small.shape
    grid = np.array([[np.percentile(small[max(0, y - 22):y + 22, max(0, x - 22):x + 22], 35)
                      for x in range(5, max(width, 6), 10)] for y in range(5, max(height, 6), 10)], np.float32)
    usual = cv2.resize(cv2.GaussianBlur(grid, (0, 0), 1.2), green.shape[::-1], interpolation=cv2.INTER_LINEAR)
    parts = cv2.morphologyEx((green > 2.2 * usual + .04).astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 13)))
    cores = cv2.erode(parts, np.ones((7, 7))) > 0
    panel = (cv2.dilate(parts, np.ones((27, 27))) == 0) & (green < 1.6 * usual + .02)
    return parts, cores, panel


# ---------------------------------------------------------------- helpers
def _wide_blur(image, sigma):
    """Large Gaussian blur, done at an eighth of the size."""
    small = cv2.resize(image, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / 8, borderType=cv2.BORDER_REFLECT)
    return cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)


def _average_within(image, mask, sigma):
    """Wide blur that only counts pixels inside the mask."""
    mask = mask.astype(np.float32)
    return _wide_blur(image * mask[..., None], sigma) / (_wide_blur(mask, sigma)[..., None] + 1e-5)
