"""Spectral-bin classifier, point regression controls and fixed frozen-head blending."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GRID = np.arange(42.0, 180.01, 0.5)
HZ = GRID[::4]


def transform(spectra, context):
    p = np.asarray(spectra, float)
    p = p / p.sum(2, keepdims=True)
    sm = gaussian_filter1d(p, 2, axis=2, mode="nearest")
    peaks = GRID[np.argmax(sm, axis=2)]
    top = np.max(sm, axis=2)
    entropy = -np.sum(p * np.log(p + 1e-14), axis=2) / np.log(len(GRID))
    agreement = np.median(abs(peaks[:, :, None] - peaks[:, None, :]), axis=2)
    qs = np.concatenate(
        [GRID[(np.cumsum(p, axis=2) < q).sum(2).clip(0, 276)] for q in [0.25, 0.5, 0.75]], axis=1
    )
    ctx = np.concatenate([context, peaks, qs, entropy, agreement, top], axis=1)
    zlog = np.log(p + 1e-12)
    zlog = (zlog - zlog.mean(2, keepdims=True)) / np.maximum(0.05, zlog.std(2, keepdims=True))
    local = np.log(maximum_filter1d(sm, 9, axis=2) + 1e-12) - np.log(
        gaussian_filter1d(sm, 16, axis=2) + 1e-12
    )
    fam = np.stack([zlog[:, :2].max(1), zlog[:, 2], zlog[:, 3:].mean(1)], axis=1)
    feats = [np.broadcast_to(HZ, (len(p), len(HZ)))[:, :, None]]
    for v in [
        zlog,
        local,
        np.broadcast_to((sm / top[:, :, None]), p.shape),
        fam.min(1, keepdims=True),
        fam.mean(1, keepdims=True),
    ]:
        feats.append(v[:, :, ::4].transpose(0, 2, 1))
    # A strong half-frequency rival can indicate double counting. Keep a separate missing flag at the lower boundary.
    for factor in [0.5, 2]:
        jj = np.rint((HZ * factor - 42) / 0.5).astype(int)
        val = fam[:, :, np.clip(jj, 0, 276)].mean(1)
        val[:, (jj < 0) | (jj > 276)] = np.nan
        feats.append(val[:, :, None])
    features = ctx[:, None, np.r_[np.arange(15), np.arange(35, 50)]]
    feats.append(np.repeat(features, len(HZ), axis=1))
    return ctx, np.concatenate(feats, axis=2).astype("float32")


def weight(data):
    # Unit mass per person, then per original clip, then per available view.
    return (
        1
        / (
            data.groupby("person").key.transform("nunique")
            * data.groupby("key").key.transform("size")
        )
    ).to_numpy()


def posterior_center(mass, median=True, temperature=1.0):
    mass = np.maximum(1e-7, mass) ** (1 / temperature)
    mass /= mass.sum(1, keepdims=True)
    if not median:
        return mass @ HZ
    # Interpolate for a smooth posterior median on the 2 bpm grid.
    return np.array([np.interp(0.5, np.cumsum(a) - a / 2, HZ) for a in mass])


def fit_predict(train, test, ctx, bins, data):
    w = weight(data.iloc[train])
    w = w / w.mean()
    yt = data.truth.to_numpy()[train]
    outs = {}
    for name, est in [
        (
            "ridge",
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=150)),
        ),
        (
            "extra",
            ExtraTreesRegressor(
                n_estimators=140,
                max_features=0.65,
                min_samples_leaf=15,
                random_state=20261211,
                n_jobs=2,
            ),
        ),
    ]:
        est.fit(
            ctx[train],
            yt,
            **({"ridge__sample_weight": w} if name == "ridge" else {"sample_weight": w}),
        )
        outs[name] = est.predict(ctx[test])
    shape = bins.shape[-1]
    d = bins[train].reshape(-1, shape)
    label = (abs(yt[:, None] - HZ) <= 5).reshape(-1)
    for leaves in [7, 15]:
        learner = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            max_iter=95,
            learning_rate=0.07,
            min_samples_leaf=120,
            l2_regularization=7.0,
            early_stopping=False,
            random_state=11,
        )
        learner.fit(d, label, sample_weight=np.repeat(w, len(HZ)))
        prob = learner.predict_proba(bins[test].reshape(-1, shape))[:, 1].reshape(-1, len(HZ))
        for t in [0.6, 1.0]:
            outs[f"bin{leaves}_t{t}"] = posterior_center(prob, temperature=t)
    return outs
