"""Exposure-aware OD HR add-on. Consume one completed OD joint run."""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from optics import BPM, powers
from readout import posterior_center, transform
from scipy.special import expit


def class_probability(bins, model):
    shape = bins.shape[:2]
    xx = bins.reshape(-1, bins.shape[-1])
    ix = np.arange(len(xx))
    score = np.full(len(ix), model["intercept"])
    for tree in model["trees"]:
        value, feat, threshold, missing, left, right, leaf = map(np.asarray, tree)
        node = np.zeros(len(ix), int)
        while not np.all(leaf[node]):
            active = ix[~leaf[node].astype(bool)]
            nd = node[active]
            vals = xx[active, feat[nd]]
            go = np.where(np.isnan(vals), missing[nd], vals <= threshold[nd])
            node[active] = np.where(go, left[nd], right[nd])
        score += value[node]
    return expit(score).reshape(shape)


def improved(s, cap, aux, guard, model):
    guard = np.asarray(guard)
    s = np.asarray(s, dtype=np.float32)
    _, bins = transform(s, cap)
    coarse = posterior_center(class_probability(bins, model), temperature=0.6)
    rates = BPM[aux.argmax(2)]
    target = np.median(rates[:, :6], axis=1)
    original = 42 + 0.5 * s.argmax(2)
    spread = np.ptp(rates[:, [0, 2, 3, 5]], 1)
    independent = np.min(np.abs(original[:, 2:] - target[:, None]), axis=1)
    gate = (spread <= 5) & (independent <= 5)
    normal = (
        guard
        + 0.25 * gate * np.clip(target - guard, -16, 16)
        + 0.16 * np.clip(coarse - guard, -16, 16)
    )
    cell = (2 * cap[:, 5] + cap[:, 4]).astype(int)
    dark_target = 0.5 * (np.array(model["prior"])[cell] + coarse)
    dim_read = guard + 0.65 * np.clip(dark_target - guard, -30, 30)
    bright_read = guard + 0.4 * np.clip(coarse - guard, -22, 22)
    dim = np.clip((45 - cap[:, 7]) / 15, 0, 1)
    bright = np.clip((cap[:, 7] - 97) / 16, 0, 1)
    return (1 - dim) * ((1 - bright) * normal + bright * bright_read) + dim * dim_read


def read(run, release, model_path):
    ref = json.loads((run / "od_refined.json").read_bytes())
    original = json.loads((run / "result.json").read_bytes())
    front = json.loads((run / "frontend.json").read_bytes())
    if not (ref["video_sha256"] == original["video_sha256"] == front["video_sha256"]):
        raise ValueError("The OD prediction and its cached features come from different videos.")
    guard = ref["correlated_family_guard"]
    if guard is None:
        return None
    sys.path.insert(0, str(release / "runtime"))
    from joint_core import MODELS, windows
    from joint_fallback import trace_features

    with np.load(run / "trace.npz") as z:
        t, v, x, b = (z[k] for k in ("t", "valid", "rgb_mean", "boxes"))
    spec = windows(t, v, x, 10, 2.5)
    with np.load(run / "experts.npz") as z:
        s = np.stack([*np.mean([p for _, p in spec], 0), *[z[n] for n in MODELS]])
    bit = front["source_bitrate"]
    fps = front.get("source_fps") or round(float(Fraction(front["source_avg_frame_rate"])), 4)
    task = ref["activity"] == "Task"
    cap = np.r_[
        np.log1p(bit / 1e6),
        np.log(front["source_width"] * front["source_height"]),
        np.log(fps),
        float(front["source_codec"] in ("hevc", "h265")),
        float(task),
        float(bit < 4e6),
        np.nanmedian(x[v.astype(bool)], axis=0),
        np.nanstd(x[v.astype(bool)], axis=0),
        trace_features(t, v.astype(bool), x, b),
    ]
    return float(
        improved(
            s[None],
            cap[None],
            powers(t, v, x, b)[None].astype("float32"),
            [guard],
            json.loads(model_path.read_bytes()),
        )[0]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path(__file__).with_name("od_hr_model.json"))
    args = p.parse_args()
    ans = read(args.run, args.release, args.model)
    print(json.dumps({"hr_bpm": ans, "abstain": ans is None}, allow_nan=False))
