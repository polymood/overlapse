"""Conversion between stored sRGB values and linear light."""
import numpy as np


def to_linear(srgb_bytes):
    """8 bit sRGB -> linear light, 0..1."""
    value = np.asarray(srgb_bytes, np.float32) / 255
    return np.where(value < .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(linear):
    """Linear light -> sRGB, both 0..1."""
    value = np.clip(linear, 0, 1)
    curve = 1.055 * np.power(value, 1 / 2.4, dtype=np.float32) - .055
    return np.where(value < .0031308, 12.92 * value, curve).astype(np.float32)
