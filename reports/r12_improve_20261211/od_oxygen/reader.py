"""Frozen OD oxygen readout. Expects the same trace tuple as the released Round 2 reader."""

import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from optics import extract
from recover import correct_dark
from risk import score as risk_score
from state import updated

H = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def load_assets(reports):
    base = reports / "od_dual_validation_20261130"
    study = reports / "r23_two_routes_followup_20261205"
    sys.path[:0] = [str(base / "o2"), str(study / "od")]
    import o2
    from oxygen_reader import read

    return dict(
        o2=o2,
        phase=read,
        tail=module("tail_oxy", base / "tail/run.py"),
        context=module(
            "legacy_features", reports / "dev_followup_20261129/video_context/context.py"
        ),
        state=joblib.load(base / "o2/portable.joblib"),
        tails=joblib.load(base / "tail/model.joblib"),
        correction=json.loads((study / "od/od_oxygen_model.json").read_bytes()),
        p=np.array(json.loads((H / "state_prior.json").read_bytes())["p_active"]),
        risk=joblib.load(H / "phys_risk.joblib")["contrast"],
        restore=joblib.load(H / "mask_restore.joblib"),
    )


def mask_recover(pack, raw):
    mu, sc = pack["med"], pack["scale"]
    z = np.clip(np.nan_to_num((raw - mu) / sc), -6, 6)
    d = np.r_[z, np.isfinite(raw).mean()][None]
    return mu + sc * np.clip(
        0.5 * (z + pack["lin"].predict(d)[0] + pack["tree"].predict(d)[0]), -6, 6
    )


def estimate(samples, assets, condition="unknown", activity=None):
    if activity not in ["Resting", "Task", "Walking", None]:
        raise ValueError("Unrecognized capture activity.")
    valid_tags = ["C" + str(i) for i in range(1, 8)] + ["native", "unknown"]
    if condition not in valid_tags:
        raise ValueError("Unrecognized condition tag.")
    buf = []
    end = 0
    for at, _, obs in samples:
        buf.append((at, *obs[:6]))
        if at >= 30:
            end = 30
            break
        end = 5 * int(at // 5)
    if end < 10:
        return None
    t, sites, face_box, site_valid, oval, box, ok = map(np.asarray, zip(*buf))
    o2 = assets["o2"]
    timings = [10, end]
    raw = [o2.trace_features(t, box, oval, ok, e) for e in timings]
    z = np.array(raw).copy()
    if condition == "C7":
        z = mask_recover(assets["restore"], np.concatenate(raw)).reshape(2, -1)
    if condition == "C1":
        rgb = correct_dark(oval)
        z = np.stack([o2.trace_features(t, box, rgb, ok, e) for e in timings])
    original = []
    modified = []
    warnings = []
    forest, impute, rates, threshold = assets["state"]["legacy"][1]
    for j, e in enumerate(timings):
        h = "first" if e == 10 else "last"
        valid = t <= e
        f = raw[j][None]
        pack = assets["state"]["extra"][h]
        states, _ = o2.evaluate_matrix(pack, f)
        state = float(states[0, 1])
        n, risk = assets["context"].features(
            dict(
                t=t[valid],
                boxes=box[valid],
                rgb=np.repeat(oval[valid, None], 3, 1),
                face=ok[valid],
                pixels=np.repeat(ok[valid, None], 3, 1),
            ),
            False,
        )
        leaves = forest.apply(np.where(np.isfinite(risk), risk, impute)[None])[0]
        alarm = n > 0 and np.mean([rate[key] for rate, key in zip(rates, leaves)]) > threshold
        _, warning, value = assets["tail"].predict(
            assets["tails"][h], f, np.array([state - 2 * alarm])
        )
        value = float(value[0])
        w = bool(warning[0])
        adj = state
        if not w and np.isfinite(raw[j]).any():
            if activity is not None:
                adj = updated(
                    pack, z[j, None], np.array([activity != "Resting"]), assets["p"], 0.5, True
                )[0]
            elif condition in ["C1", "C7"]:
                adj = o2.evaluate_matrix(pack, z[j, None])[0][0, 1]
        original.append(value)
        modified.append(value + adj - state)
        warnings.append(w)

    def combine(pair):
        return pair[-1] if warnings[-1] else np.mean(pair)

    old = combine(original)
    base, phase = assets["phase"](assets["correction"], t, sites, site_valid, end, old, original[0])
    state_delta = float(np.clip(combine(modified) - old, -1.5, 1.5))
    correction = 0.0
    if activity == "Resting" and np.sum(np.isfinite(sites[t <= end]).all((1, 2))) >= 20:
        a = extract(t, np.concatenate([sites, oval[:, None, :]], axis=1), face_box, end)
        correction = -0.5 * np.clip(risk_score(assets["risk"], pd.DataFrame([a]))[0], -1, 2)
    return dict(
        end_s=end,
        base=float(base),
        state_delta=state_delta,
        contrast_delta=float(correction),
        estimate=float(np.clip(base + state_delta + correction, 0, 100)),
        warning=warnings[-1],
        phase=bool(phase),
        annotated_activity=activity is not None,
        condition=condition,
    )
