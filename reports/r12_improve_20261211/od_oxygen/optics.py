"""Oxygen features available at a single update from three skin sites and the face oval."""

import gzip
import json

import numpy as np
from scipy.signal import detrend


def read_stream(path):
    with gzip.open(path, "rt") as f:
        r = [json.loads(line) for line in f]
    t = np.array([v[0] for v in r])
    col = np.array([v[2] for v in r], float)
    oval = np.array([v[5] for v in r], float)
    box = np.array([v[3] for v in r], float)
    return t, np.concatenate((col, oval[:, None, :]), axis=1), box


def extract(t, colors, box, end):
    take = (t <= end + 1e-8) & (t >= max(0, end - 30))
    t, colors, box = t[take], colors[take], box[take]
    result = {}

    def add(prefix, names, vals):
        result.update({prefix + "_" + k: float(v) for k, v in zip(names, vals)})

    scale = np.sqrt(np.prod(np.maximum(0, box[:, 2:] - box[:, :2]), axis=1))
    good = np.isfinite(scale) & (scale > 1)
    if good.sum() >= 5:
        sizes = scale[good]
        center = (box[good, :2] + box[good, 2:]) * 0.5
        tt = t[good]
        for lag in (0.2, 1.0):
            k = np.searchsorted(tt, tt + lag)
            ok = k < len(tt)
            if ok.sum():
                delta = np.abs(center[k[ok]] - center[ok]) / np.median(sizes)
                add(
                    "motion" + str(lag),
                    ["x", "y", "size"],
                    [*np.median(delta, axis=0), np.median(abs(np.log(sizes[k[ok]] / sizes[ok])))],
                )
    add(
        "acquisition",
        ["box_px", "fps", "box_fraction"],
        [
            np.median(scale[good]) if good.any() else np.nan,
            1 / np.median(np.diff(t)) if len(t) > 1 else np.nan,
            good.mean(),
        ],
    )
    for name, p in zip(["fore", "left", "right", "oval"], colors.transpose(1, 0, 2)):
        valid = np.isfinite(p).all(1) & (p > 1).all(1)
        result[name + "_support"] = valid.mean()
        ts = t[valid]
        x = np.log(np.maximum(1, p[valid]))
        if len(ts) < 15:
            continue
        ratios = x[:, [0, 2]] - x[:, [1]]
        add(name + "_dc", ["rg", "bg", "g"], [*np.median(ratios, axis=0), np.median(x[:, 1])])
        add(
            name + "_colorvar",
            ["rg", "bg", "g"],
            np.percentile(np.c_[ratios, x[:, 1]], 90, axis=0)
            - np.percentile(np.c_[ratios, x[:, 1]], 10, axis=0),
        )
        spectral = []
        for start in np.arange(max(t[0], end - 30), end - 7.99, 4):
            q = start + np.arange(160) / 20
            z = (ts >= start - 0.12) & (ts <= q[-1] + 0.12)
            if (
                z.sum() < 15
                or ts[z][0] > start + 0.25
                or q[-1] - ts[z][-1] > 0.25
                or np.diff(ts[z]).max() > 0.45
            ):
                continue
            u = detrend(np.stack([np.interp(q, ts[z], row[z]) for row in x.T], axis=1), axis=0)
            bound = np.maximum(0.0005, 6 * np.median(np.abs(u - np.median(u, axis=0)), axis=0))
            u = np.clip(u, -bound, bound)
            freq = np.fft.rfftfreq(256, 0.05)
            wave = np.fft.rfft(u * np.hanning(len(q))[:, None], 256, axis=0)
            power = np.abs(wave) ** 2
            band = (freq >= 0.7) & (freq <= 3)
            chrom = wave[:, 1] - wave[:, 2]
            other = wave[:, 1] + wave[:, 2] - 2 * wave[:, 0]
            ratio = np.sqrt(np.sum(abs(chrom[band]) ** 2) / (1e-10 + np.sum(abs(other[band]) ** 2)))
            pos = chrom + ratio * other
            peak = freq[band][np.argmax(abs(pos[band]))]
            near = (abs(freq - peak) <= 0.17) & band
            ac = np.log(np.maximum(power[near].sum(0), 1e-10)) * 0.5
            background = np.log(np.maximum(power[(freq > 3.1) & (freq < 5)].mean(0), 1e-10)) * 0.5
            projected = (wave[near] * np.conj(pos[near, None])).sum(0) / (
                np.sqrt(power[near].sum(0) * (abs(pos[near]) ** 2).sum()) + 1e-12
            )
            spectral.append(
                [
                    ac[0] - ac[1],
                    ac[2] - ac[1],
                    ac[1],
                    background[0] - background[1],
                    background[2] - background[1],
                    *projected.real,
                    *np.abs(projected.imag),
                ]
            )
        if spectral:
            add(
                name + "_pulse",
                [
                    "rg",
                    "bg",
                    "g",
                    "noise_rg",
                    "noise_bg",
                    "proj_r",
                    "proj_g",
                    "proj_b",
                    "lag_r",
                    "lag_g",
                    "lag_b",
                ],
                np.median(spectral, axis=0),
            )
    for feat in [
        "dc_rg",
        "dc_bg",
        "dc_g",
        "pulse_rg",
        "pulse_bg",
        "pulse_g",
        "pulse_proj_r",
        "pulse_proj_b",
    ]:
        l, r, f, o = [result.get(s + "_" + feat, np.nan) for s in ["left", "right", "fore", "oval"]]
        cheeks = np.array([l, r])
        cheeks = cheeks[np.isfinite(cheeks)]
        add(
            "diff_" + feat,
            ["fore_oval", "cheeks_oval", "fore_cheeks", "asym"],
            [
                f - o,
                np.mean(cheeks) - o if len(cheeks) else np.nan,
                f - np.mean(cheeks) if len(cheeks) else np.nan,
                abs(l - r),
            ],
        )
    return result
