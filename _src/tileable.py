"""Безшовний шум і карта нормалей X-Plane для генераторів покриттів і металу."""
import numpy as np


def noise(rng, height, width, sigma_y, sigma_x=None):
    """Гаусів шум, періодичний по обох осях, приведений до середнього 0 і відхилення 1; sigma у пікселях."""
    sigma_x = sigma_y if sigma_x is None else sigma_x
    fy, fx = np.fft.fftfreq(height)[:, None], np.fft.rfftfreq(width)[None]
    kernel = np.exp(-2 * np.pi ** 2 * ((fy * sigma_y) ** 2 + (fx * sigma_x) ** 2))
    n = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((height, width))) * kernel, s=(height, width))
    return (n - n.mean()) / n.std()


def normal_map(height_px, gloss, metal=0):
    """height_px: висота в пікселях текстури; gloss, metal 0-255 (число або масив). RGBA для NORMAL_METALNESS."""
    gx = (np.roll(height_px, -1, 1) - np.roll(height_px, 1, 1)) / 2
    gy = (np.roll(height_px, -1, 0) - np.roll(height_px, 1, 0)) / 2
    ln = np.sqrt(gx ** 2 + gy ** 2 + 1)
    out = np.zeros(height_px.shape + (4,), np.uint8)
    out[..., 0] = np.clip(128 - 127 * gx / ln, 0, 255); out[..., 1] = np.clip(128 + 127 * gy / ln, 0, 255)
    out[..., 2] = metal; out[..., 3] = np.clip(gloss, 0, 255)
    return out
