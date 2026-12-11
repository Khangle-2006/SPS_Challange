"""Motion-regressed, whole-recording chromatic spectral estimates from the current input only."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import dpss

BPM = np.arange(42.0, 181.0)


def powers(t, ok, rgb, box):
    use = ok.astype(bool) & np.isfinite(rgb).all(1) & (rgb > 0).all(1) & np.isfinite(box).all(1)
    if use.sum() < 24:
        return np.ones((8, len(BPM))) / len(BPM)
    ts = t[use]
    rr = rgb[use]
    bb = box[use]
    grid = np.arange(ts.min(), ts.max(), 1 / 20.0)
    if len(grid) < 60:
        return np.ones((8, len(BPM))) / len(BPM)
    # Interpolate solely inside contiguous runs. Downweight frames near long gaps.
    ix = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
    cov = (ts[ix] - ts[ix - 1]) <= 0.35
    if sum(cov) < 60:
        return np.ones((8, len(BPM))) / len(BPM)

    def interpolate(v):
        return np.stack([np.interp(grid, ts, a) for a in v.T], axis=1)

    x = interpolate(np.log(rr))
    motion = interpolate(
        np.c_[(bb[:, :2] + bb[:, 2:]) / 2, np.log(np.maximum(bb[:, 2:] - bb[:, :2], 1))]
    )
    sos = butter(2, [0.58, 3.8], btype="bandpass", fs=20, output="sos")
    x = sosfiltfilt(sos, x, axis=0)
    m = sosfiltfilt(sos, motion, axis=0)
    # Regress small translations and size changes including a one-frame delay.
    m = np.c_[m, np.roll(m, 1, axis=0)]
    m = m / np.maximum(np.std(m, axis=0), 0.0001)
    beta = np.linalg.solve(
        m[cov].T @ m[cov] + np.eye(m.shape[1]) * 0.25 * cov.sum(), m[cov].T @ x[cov]
    )
    residual = x - m @ beta

    def chromatic(x):
        r, g, b = x.T
        u = g - b
        v = g + b - 2 * r
        pos = u + v * np.std(u[cov]) / max(1e-8, np.std(v[cov]))
        return [g - r, g - (r + b) / 2, pos]

    q = np.stack([*chromatic(x), *chromatic(residual), np.mean(x, axis=1)], 1)
    n = len(q)
    tapers = dpss(n, 2, Kmax=3)
    fft = np.fft.rfft(tapers[:, :, None] * (cov[:, None] * q)[None, :, :], n=max(4096, n), axis=1)
    freq = np.fft.rfftfreq(max(4096, n), 1 / 20) * 60

    def convert(y):
        a = np.array([np.interp(BPM, freq, x) for x in y.T])
        return (a + 1e-16) / (a + 1e-16).sum(1, keepdims=True)

    spec = convert(np.mean(abs(fft) ** 2, axis=0))
    mv = convert(
        np.mean(
            abs(
                np.fft.rfft(
                    tapers[:, :, None] * (cov[:, None] * m)[None, :, :], n=max(4096, n), axis=1
                )
            )
            ** 2,
            axis=(0, 2),
        )[:, None]
    )
    return np.concatenate([spec, mv], 0)
