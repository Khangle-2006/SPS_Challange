"""Spectral-only detector of two synthetic stress modes, one prediction per video."""

import numpy as np
from reader import predict
from runtime_features import BPM, grid, segments, take, track
from scipy.special import softmax


def signature(z):
    # No participant, reference, image metadata or condition tag is used.
    z = np.asarray(z)
    curves = np.stack([z.mean(0), z.std(0)])
    bins = np.array_split(np.arange(len(BPM)), 12)
    levels = np.stack([curves[:, :, ii].mean(2) for ii in bins], axis=-1).ravel()
    peaks = BPM[z.argmax(2)]
    sharp = z.max(2)
    entropy = (-softmax(3 * z, axis=2) * np.log(softmax(3 * z, axis=2) + 1e-12)).sum(2)
    agree = np.median(np.abs(peaks[:, :, None] - peaks[:, None, :]), axis=0)
    return np.r_[
        levels,
        np.median(sharp, 0),
        np.median(entropy, 0),
        np.std(peaks, 0),
        agree[np.triu_indices(6, 1)],
    ]


def predict_blind(bundle, t, base, z, *, standardized=True):
    if not standardized:
        a = np.log(np.asarray(z, dtype=float) + 1e-30)
        z = ((a - a.mean(2, keepdims=True)) / np.maximum(a.std(2, keepdims=True), 1e-14)).astype(
            "float32"
        )
    router = bundle["router"]
    probs = dict(zip(router.classes_, router.predict_proba(signature(z)[None])[0]))
    mode = "C1" if probs["C1"] > 0.45 else ("C7" if probs["C7"] > 0.45 else "default")
    if mode == "C1":
        B = z[:, :, take].transpose(0, 2, 1)
        X = np.concatenate(
            [
                B,
                np.broadcast_to(np.median(B, axis=0), B.shape),
                np.broadcast_to(-(((grid[:, None] - 80) / 32) ** 2), (*B.shape[:2], 1)),
            ],
            axis=2,
        )
        logits = X @ bundle["weak_weights"]
        result = np.asarray(base, dtype=float).copy()
        for ix in segments(np.asarray(t)):
            result[ix] = 0.5 * (base[ix] + track(logits[ix], 4, 0.03))
    else:
        result = predict(bundle, t, base, z, condition=mode, standardized=True)
    return result, mode
