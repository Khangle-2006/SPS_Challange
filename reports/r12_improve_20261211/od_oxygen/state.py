"""Condition existing latent-state oxygen posteriors on the supplied capture activity."""

import numpy as np


def prior_table(d):
    w = 1 / d.groupby("person").recording.transform("size").to_numpy()
    activity = (d.activity != "Resting").to_numpy()
    s = np.where(d["group"] == "Abnormal", 0, np.where(activity, 2, 1))
    overall = np.average(activity, weights=w)
    return np.array(
        [
            (np.dot(w[s == k], activity[s == k]) + 2 * overall) / (w[s == k].sum() + 2)
            for k in range(3)
        ]
    )


def updated(pack, x, activity, prior, beta=0.5, continuous=False):
    xx = np.clip(np.nan_to_num((x - pack["center"]) / pack["scale"]), -3, 3)
    p = 0.5 * (pack["lr"].predict_proba(xx) + pack["tree"].predict_proba(xx))
    l = np.where(np.asarray(activity, bool)[:, None], prior[None], 1 - prior[None]) ** beta
    p = p * l
    p /= p.sum(1, keepdims=True)
    c = p @ pack["cdfs"]
    levels = np.arange(60, 101)
    j = np.argmax(c >= 0.5 - 1e-12, axis=1)
    if continuous:
        i = np.arange(len(x))
        before = np.where(j > 0, c[i, np.maximum(0, j - 1)], 0)
        return levels[j] - 0.5 + (0.5 - before) / np.maximum(c[i, j] - before, 1e-10)
    return levels[j].astype(float)
