"""Offline MCD pulse-rate research reader, for Round 1 and Round 2.

Supply baseline P4m HR on its ordinary valid windows (bpm), their start times
(seconds), and six spectra in CNN, POS, CHROM, FacePhys.rlap, ME-chunk.pure,
ME-flow.pure order. The standard one-sided in-band 4096/30 FFT grid has 314 bins.
The reader does not take clinical references, subject identifiers or visit metadata.
"""

import numpy as np
from runtime_features import (
    BPM,
    coherent_sources,
    features,
    grid,
    optional_features,
    respiratory_context,
    segments,
    take,
    track,
)


def predict(bundle, starts, baseline, spectra, *, condition=None, roi=None, standardized=False):
    """Return one rate per input row. Supply one recording per call.

    Without a condition tag the same default is used for every video. The C1
    route requires t, blk, fill, valid and box arrays from degraded frames.
    These are the frame clock, 6x6 RGB means of a 36x36 oval crop, per-cell
    occupied-pixel counts out of 36, the face mask availability and the
    four pixel coordinates of its bounding box. Include only P4m valid rows
    and write other rows back as abstentions in the calling application.
    """
    starts = np.round(np.asarray(starts, dtype=float), 3)
    base = np.asarray(baseline, dtype=float)
    raw = np.asarray(spectra)
    if base.ndim != 1 or starts.shape != base.shape or raw.shape != (len(base), 6, len(BPM)):
        raise ValueError("Inputs have incompatible dimensions.")
    if not np.isfinite(raw).all() or not np.isfinite(base).all() or np.any(np.diff(starts) <= 0):
        raise ValueError("Provide finite valid observations in chronological order.")
    if not len(base):
        return base.copy()
    if standardized:
        six = raw.astype("float32")
    else:
        if np.any(raw < 0):
            raise ValueError("Power spectra must be nonnegative.")
        log = np.log(raw.astype(float) + 1e-30)
        six = (
            (log - log.mean(2, keepdims=True)) / np.maximum(log.std(2, keepdims=True), 1e-14)
        ).astype("float32")
    four = np.concatenate([six[:, :3], six[:, 3:].mean(1, keepdims=True)], axis=1)
    if condition == "C1":
        if roi is None:
            raise ValueError("The C1 readout requires the observed face ROI trace.")
        t, blk, fill, valid, box = [
            np.asarray(roi[k]) for k in ["t", "blk", "fill", "valid", "box"]
        ]
        region = optional_features(t, blk, fill, valid, starts)
        raw = np.concatenate([four[:, :, take].transpose(0, 2, 1), region], axis=2)
        mix = np.concatenate(
            [raw, np.broadcast_to(np.median(raw, axis=0), raw.shape)], axis=2
        ).astype(float)
        mix -= mix.mean(1, keepdims=True)
        mix /= np.maximum(mix.std(1, keepdims=True), 0.3)
        motion = coherent_sources(t, blk, fill, valid, box, starts)
        prior = np.broadcast_to(-(((grid[:, None] - 80) / 32) ** 2), (*mix.shape[:2], 1))
        X = np.concatenate(
            [
                np.clip(mix, -4, 4),
                motion,
                np.broadcast_to(np.median(motion, axis=0), motion.shape),
                prior,
            ],
            axis=2,
        )
        logits = X @ bundle["coherence_weights"]
        context = respiratory_context(t, box, fill, valid)
        xx = np.clip(
            np.nan_to_num((context - bundle["context_center"]) / bundle["context_scale"]), -3, 3
        )
        pr = float(bundle["context_model"].predict(xx[None])[0])

    def learned(spectra, model, sd):
        windows = features(spectra)
        scores = model.decision_function(windows.reshape(-1, windows.shape[-1]))
        return track(scores.reshape(len(spectra), -1), sd, 0.03)

    pred = np.empty(len(base))
    for ix in segments(starts):
        if condition == "C1":
            pred[ix] = 0.5 * base[ix] + 0.25 * track(logits[ix], 4, 0.03) + 0.25 * pr
        elif condition == "C7":
            pred[ix] = 0.5 * (base[ix] + learned(four[ix], bundle["four"], 3))
        else:
            pred[ix] = 0.5 * (
                learned(four[ix], bundle["four"], 7) + learned(six[ix], bundle["six"], 7)
            )
    return pred
