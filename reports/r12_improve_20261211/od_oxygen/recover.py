"""Color recovery for declared gain/noise and known blue-mask stress tests."""

import numpy as np
from scipy.special import ndtr


# Expected digital number after additive Gaussian noise and 8-bit clipping.
def noise_curve(gain=0.25, sd=25.5):
    raw = np.arange(256.0, dtype=float)
    u = raw * gain

    def relu(v):
        return v * ndtr(v / sd) + sd * np.exp(-0.5 * (v / sd) ** 2) / np.sqrt(2 * np.pi)

    return raw, relu(u) - relu(u - 255)


def correct_dark(rgb, occupancy=0.78):
    raw, obs = noise_curve()
    return occupancy * np.interp(rgb / occupancy, obs, raw)


def correct_mask(t, oval, fore, scale, occupancy=0.78):
    x = oval.astype(float)
    expected = fore * np.array(scale)
    blue = np.array([167, 199, 231]) * occupancy
    ok = np.isfinite(expected).all(1) & np.isfinite(x).all(1) & (fore > 1).all(1) & (x > 1).all(1)
    if ok.sum() < 20:
        return x.copy(), False
    v = blue - expected[ok]
    frac = np.sum((x[ok] - expected[ok]) * v, axis=1) / np.maximum((v * v).sum(1), 1)
    k = float(np.clip(np.median(frac), 0.1, 0.78))
    clean = np.clip((x - k * blue) / (1 - k), 0.5, 255)
    return clean, True
