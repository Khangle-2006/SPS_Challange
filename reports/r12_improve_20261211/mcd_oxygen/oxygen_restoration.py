"""Camera-only MCD SpO2 readout. Use the existing public 10-second video window clock."""

from pathlib import Path

import numpy as np
from scipy.signal import detrend

COLUMNS = [
    "dc_rg",
    "dc_bg",
    "ac_rg",
    "ac_bg",
    "pulse_rg",
    "pulse_bg",
    "log_g",
    "log_green_amp",
    "green_quality",
    "rg_lock",
    "bg_lock",
    "response_high",
]


def load(path=None):
    with np.load(
        path or Path(__file__).with_name("mcd_oxygen_restoration.npz"), allow_pickle=False
    ) as z:
        params = {k: z[k] for k in z}
    if params["feature_names"].tolist() != COLUMNS:
        raise ValueError("Feature layout mismatch")
    return params


def features(t, rgb, ok, end):
    """Use only the last ten seconds of timestamped, masked face-crop RGB (0..255)."""
    t = np.asarray(t)
    rgb = np.asarray(rgb)
    ok = np.asarray(ok, dtype=bool)
    lo = t.searchsorted(end - 10, side="left")
    hi = t.searchsorted(end, side="right")
    ts = t[lo:hi]
    x = rgb[lo:hi]
    keep = ok[lo:hi] & np.isfinite(x).all(axis=1) & (x > 1).all(axis=1)
    ts = ts[keep]
    x = x[keep]
    if len(ts) < 20 or np.diff(np.r_[end - 10, ts, end]).max() > 0.3:
        return np.full(len(COLUMNS), np.nan)
    grid = end - 10 + np.arange(200) / 20
    x = np.stack([np.interp(grid, ts, c) for c in x.T], axis=1)
    dc = x.mean(0)
    ac = detrend(x / dc, axis=0)
    win = np.hanning(200)
    ft = np.fft.rfft(win[:, None] * ac, n=512, axis=0)
    psd = abs(ft) ** 2
    fr = np.fft.rfftfreq(512, 0.05)
    band = (fr >= 0.7) & (fr <= 3.0)
    s1 = ac[:, 1] - ac[:, 2]
    s2 = ac[:, 1] + ac[:, 2] - 2 * ac[:, 0]
    pos = s1 + s1.std() / max(s2.std(), 1e-10) * s2
    peak = fr[band][np.argmax(abs(np.fft.rfft(win * pos, n=512))[band] ** 2)]
    out = []
    for val in [dc, np.sqrt(psd[band].sum(0)), np.sqrt(psd[abs(fr - peak) <= 0.1].sum(0))]:
        r, g, b = np.log(np.maximum(val, 1e-10))
        out.extend([r - g, b - g])
    k = np.argmax(psd[band, 1]) + np.flatnonzero(band)[0]
    near = abs(np.arange(len(ft)) - k) <= 2
    gp = psd[near, 1].sum()
    out.extend(
        [
            np.log(dc[1]),
            np.log(max(1e-10, np.sqrt(gp))),
            gp / max(psd[band, 1].sum(), 1e-12),
            (ft[near, 0] * ft[near, 1].conj()).real.sum() / max(gp, 1e-12),
            (ft[near, 2] * ft[near, 1].conj()).real.sum() / max(gp, 1e-12),
            np.log(max(psd[(fr > 4) & (fr < 8)].sum(), 1e-12) / max(psd[band].sum(), 1e-12)),
        ]
    )
    return np.array(out)


def read_features(params, f):
    f = np.asarray(f, float)
    if f.shape != (len(COLUMNS),):
        raise ValueError("Expected one optical feature vector")
    x = np.clip(np.nan_to_num((f[:6] - params["center"]) / params["scale"]), -3, 3)
    raw = float(np.clip(params["intercept"] + x @ params["slope"], 0, 100))
    if not np.isfinite(f[0]):
        return raw, False
    a = np.where(np.isfinite(f), f, params["fill"]).astype("float32")
    node = params["root"].copy()
    while True:
        active = params["left"][node] >= 0
        if not active.any():
            break
        ix = node[active]
        go_left = a[params["feature"][ix]] <= params["threshold"][ix]
        node[active] = np.where(go_left, params["left"][ix], params["right"][ix])
    shift = float(np.clip(params["value"][node].mean(), -0.9, 0.9))
    return float(np.clip(raw + shift, 0, 100)), True


def predict_window(params, t, rgb, ok, end):
    return read_features(params, features(t, rgb, ok, end))
