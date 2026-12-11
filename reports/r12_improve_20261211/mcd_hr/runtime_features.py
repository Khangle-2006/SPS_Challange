"""Array-only feature extraction shared by the released MCD research reader."""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.special import softmax

hz = np.fft.rfftfreq(4096, 1 / 30)
BPM = hz[(hz >= 0.7) & (hz <= 3)] * 60
take = np.arange(0, len(BPM), 3)
grid = BPM[take]


def features(z):
    """Features for one gap-free stretch of held-out camera spectra."""
    z = np.asarray(z, dtype="float32")
    cols = []

    def add(a):
        if a.ndim == 2:
            a = a[:, None, :]
        cols.extend(a[:, i, take] for i in range(a.shape[1]))

    def tick(a):
        cols.append(np.broadcast_to(a[:, None], (len(z), len(take))))

    add(z)
    add(z - z.max(axis=2, keepdims=True))
    add(z - gaussian_filter1d(z, 18, axis=-1))
    add(maximum_filter1d(z, 9, axis=-1))
    add(gaussian_filter1d(z, 1, axis=0, mode="nearest"))
    # A persistent peak across consecutive windows raises support. A weak moving peak
    # can still be recovered using the short-context features above.
    add(np.broadcast_to(z.mean(0), z.shape))
    peaks = BPM[z.argmax(2)]
    for i in range(4):
        cols.append(np.abs(peaks[:, i, None] - grid).astype("float32").clip(0, 40))
        tick(z[:, i].max(1))
    mix = z.mean(1)
    add(mix)
    add(np.median(z, axis=1))
    add(np.min(z, axis=1))
    for scale in [0.5, 2.0]:
        target = grid * scale
        near = np.abs(BPM[:, None] - target).argmin(0)
        cols.append(np.where((target >= BPM[0]) & (target <= BPM[-1]), mix[:, near], 0))
    cols.append(np.broadcast_to((grid - 85) / 25, (len(z), len(take))))
    return np.stack(cols, axis=-1).astype("float32")


def track(logits, sd=4.0, jump=0.02, temperature=1.0):
    """Offline forward-backward filter over consecutive windows only."""
    likelihood = softmax(logits * temperature, axis=1)
    left = np.ones_like(likelihood)
    right = np.ones_like(likelihood)

    def prior(p):
        p = p / p.sum()
        v = gaussian_filter1d(p, sd / (grid[1] - grid[0]), mode="constant")
        return (1 - jump) * v / v.sum() + jump / len(grid)

    for i in range(1, len(left)):
        left[i] = prior(likelihood[i - 1] * left[i - 1])
    for i in range(len(right) - 2, -1, -1):
        right[i] = prior(likelihood[i + 1] * right[i + 1])
    p = left * likelihood * right
    p = p / p.sum(1, keepdims=True)
    # Interpolate within the median frequency bin to avoid coarse-grid snapping.
    cs = np.cumsum(p, axis=1)
    j = (cs >= 0.5).argmax(1)
    idx = np.arange(len(p))
    return np.clip(
        grid[j] + (0.5 - (cs[idx, j] - 0.5 * p[idx, j])) / p[idx, j] * (grid[1] - grid[0]),
        grid[0],
        grid[-1],
    )


def segments(starts):
    return np.split(np.arange(len(starts)), 1 + np.flatnonzero(np.abs(np.diff(starts) - 10) > 0.6))


def robust_log(x):
    y = np.log(np.maximum(x, 1e-10))
    return np.clip(
        (y - np.median(y, axis=-1, keepdims=True))
        / np.maximum(np.std(y, axis=-1, keepdims=True), 0.15),
        -5,
        6,
    )


def optional_features(t, tiles, fill, valid, starts):
    """Apply identical extraction to every window of a visit, using no clinical labels."""
    t, first, counts = np.unique(t, return_index=True, return_counts=True)
    colors = np.add.reduceat(tiles.astype("float32"), first, axis=0) / counts[:, None, None, None]
    occupancy = np.add.reduceat(fill.astype(float), first, axis=0) / counts[:, None, None]
    valid = np.logical_and.reduceat(valid, first)
    regions = np.array(
        [
            [(y, x) for y in range(6) for x in range(6) if y // 2 == a and x // 2 == b]
            for a in range(3)
            for b in range(3)
        ]
    )
    rgb = np.zeros((len(t), 9, 3))
    ok = np.zeros((len(t), 9), bool)
    for k, index in enumerate(regions):
        y, x = index.T
        weights = occupancy[:, y, x].sum(1) / 36
        rgb[:, k] = colors[:, y, x].sum(1) / np.maximum(weights[:, None], 0.01)
        ok[:, k] = valid & (weights > 0.65) & (rgb[:, k].min(1) > 1)
    result = []
    for start in starts:
        packed = []
        for duration in [10, 24, 40]:
            mid = start + 5.0
            left = max(t[0], mid - duration / 2)
            right = min(t[-1], mid + duration / 2)
            clock = np.arange(left, right, 1 / 25)
            interp = []
            for i in range(9):
                good = ok[:, i] & (t >= left - 0.15) & (t <= right + 0.15)
                if good.sum() < max(20, len(clock) * 0.20) or len(clock) < 125:
                    continue
                ts = t[good]
                if (right - ts[-1]) > 0.75 or ts[0] - left > 0.75 or np.max(np.diff(ts)) > 1.5:
                    continue
                arr = np.stack([np.interp(clock, ts, rgb[good, i, k]) for k in range(3)], axis=1)
                arr = np.log(np.maximum(arr, 1))
                arr -= gaussian_filter1d(arr, 12.5, axis=0)
                interp.append(arr)
            if not interp:
                packed.extend([np.zeros(len(take)) for _ in range(6)])
                continue
            xx = np.stack(interp).transpose(0, 2, 1)
            r, g, b = xx[:, 0], xx[:, 1], xx[:, 2]
            # Three projections: luminance-rejecting chromatic difference, POS and green.
            a, b1 = g - b, g + b - 2 * r
            pos = a + b1 * (a.std(1) / np.maximum(b1.std(1), 1e-7))[:, None]
            signals = [g - 0.5 * (r + b), pos, g]
            ff = np.fft.rfftfreq(4096, 1 / 25) * 60
            for yy in signals:
                spec = np.fft.rfft(
                    signal.detrend(yy, axis=1) * np.hanning(len(clock)), 4096, axis=1
                )
                # Compare coherent cross-region power with per-region energy; disordered noise cancels.
                for power in [abs(spec.mean(0)) ** 2, np.median(abs(spec) ** 2, axis=0)]:
                    packed.append(robust_log(np.interp(BPM, ff, power))[take])
        result.append(np.stack(packed, axis=1))
    return np.asarray(result, dtype="float32")


def whiten(x):
    vals, vec = np.linalg.eigh(x.T @ x / len(x))
    return x @ (vec @ np.diag(1 / np.sqrt(np.maximum(vals, 0.025 * np.max(vals) + 1e-10))) @ vec.T)


def lg(x):
    v = np.log(np.maximum(x, 1e-12))
    return np.clip((v - v.mean()) / max(v.std(), 0.2), -4, 4)


def coherent_sources(t, raw, fill, valid, boxes, starts):
    occupancy = fill / 36
    # Pair independent spatial regions, aggregate their six-by-six block means.
    regs = [(slice(1, 5), slice(0, 3)), (slice(1, 5), slice(3, 6)), (slice(0, 3), slice(1, 5))]
    rgb = []
    occup = []
    for y, x in regs:
        den = occupancy[:, y, x].sum((1, 2))
        rgb.append(raw[:, y, x].sum((1, 2)) / np.maximum(den[:, None], 0.1))
        occup.append(den)
    rgb = np.column_stack(rgb)
    nuis = np.column_stack([boxes, *occup])
    ok = valid & (rgb.min(1) > 1) & np.isfinite(nuis).all(1)
    t, rgb, nuis = t[ok], np.log(np.maximum(rgb[ok], 1)), nuis[ok]
    if len(t) < 3:
        return np.zeros((len(starts), len(grid), 27), "float32")
    clock = np.arange(t[0], t[-1], 1 / 24)

    def uniform(v):
        x = np.column_stack([np.interp(clock, t, col) for col in v.T])
        return x - gaussian_filter1d(x, 12, axis=0)

    color = uniform(rgb)
    motion = uniform(nuis)
    motion = np.column_stack([motion, np.gradient(motion, axis=0)])
    motion = np.clip(motion / np.maximum(np.std(motion, axis=0), 0.01), -4, 4)
    freqs = np.fft.rfftfreq(2048, 1 / 24) * 60
    feats = []
    for start in starts:
        packed = []
        for duration in [20, 45, 90]:
            a = max(0, int(np.searchsorted(clock, start + 5 - duration / 2)))
            b = min(len(clock), int(np.searchsorted(clock, start + 5 + duration / 2)))
            cc = color[a:b]
            mm = motion[a:b]
            if len(cc) < 144:
                packed.extend([np.zeros(len(grid)) for _ in range(9)])
                continue
            residual = cc - mm @ np.linalg.solve(mm.T @ mm + np.eye(mm.shape[1]) * 10, mm.T @ cc)
            for x in [residual]:
                groups = []
                for site in range(3):
                    g = whiten(x[:, 3 * site : 3 * site + 3])
                    n = min(240, len(g))
                    idx = np.arange(0, len(g) - n + 1, max(1, n // 4))
                    gw = np.stack([g[i : i + n] * np.hanning(n)[:, None] for i in idx])
                    f = np.fft.rfft(gw, 2048, axis=1)
                    groups.append(
                        np.stack(
                            [
                                np.column_stack(
                                    [
                                        np.interp(grid, freqs, one[:, i].real)
                                        + 1j * np.interp(grid, freqs, one[:, i].imag)
                                        for i in range(3)
                                    ]
                                )
                                for one in f
                            ]
                        )
                    )
                for i, j in [(0, 1), (0, 2), (1, 2)]:
                    a1, a2 = groups[i], groups[j]
                    cross = np.einsum("tfa,tfb->fab", a1, a2.conj()) / len(a1)
                    power = np.mean(abs(a1) ** 2, (0, 2)) * np.mean(abs(a2) ** 2, (0, 2))
                    energy = np.linalg.svd(cross, compute_uv=False)[:, 0]
                    coherence = energy**2 / np.maximum(9 * power, 1e-12)
                    packed.extend(
                        [
                            lg(energy),
                            lg(coherence),
                            lg(np.maximum(np.real(np.trace(cross, axis1=-2, axis2=-1)), 1e-3)),
                        ]
                    )
        feats.append(np.stack(packed, axis=1))
    return np.asarray(feats, "float32")


def respiratory_context(t, boxes, occupancy, valid):
    ok = valid
    t = t[ok]
    box = boxes[ok].astype(float)
    fill = occupancy[ok].mean((1, 2))
    t, ix = np.unique(t, return_index=True)
    box = box[ix]
    fill = fill[ix]
    if len(t) < 120 or t[-1] - t[0] < 20:
        return np.full(7, np.nan)
    clock = np.arange(t[0], t[-1], 1 / 10)
    xy = (box[:, :2] + box[:, 2:]) / 2
    wh = np.maximum(box[:, 2:] - box[:, :2], 1)
    raw = np.column_stack([xy / np.median(wh, axis=0), np.log(wh), fill / 36])
    m = np.stack([np.interp(clock, t, col) for col in raw.T])
    f, p = signal.welch(m, 10, nperseg=min(300, len(clock)), nfft=512, axis=1)
    band = (f >= 0.13) & (f <= 0.55)
    rp = p[:, band] / np.maximum(p[:, band].sum(1, keepdims=True), 1e-12)

    def rate(d):
        return f[band][d.argmax()] * 60

    return np.array(
        [
            rate(rp.mean(0)),
            rate(rp[[1, 3]].mean(0)),
            np.median(rp.max(1)),
            np.log10(max(1.0e-10, p[:, band].sum(1).mean())),
            np.log10(max(1.0e-10, p[:, (f > 0.6) & (f < 2)].sum(1).mean())),
            np.quantile(abs(np.diff(m[:2], axis=1)), 0.9),
            np.quantile(abs(np.diff(m[:2], axis=1)), 0.99),
        ]
    )
