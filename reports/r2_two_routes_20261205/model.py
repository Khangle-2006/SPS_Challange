"""Fit one optical SpO2 reader for MCD and UBFC1. Results on UBFC2 are inference only."""
from pathlib import Path
import json

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
FEATURES = ["dc_rg", "dc_bg", "ac_rg", "ac_bg", "pulse_rg", "pulse_bg"]
RIDGE = 1.0
METHODS = ["spo2_pct", "pooled_median", "within_median", "within_ridge",
           "other_ridge", "fixed98", "fixed97", "od_reader"]


def training_weights(frame):
    """Equal mass per dataset, then per person, recording, and update."""
    domains = frame.dataset.nunique()
    people = frame.groupby("dataset").person.transform("nunique")
    recs = frame.groupby(["dataset", "person"]).rec.transform("nunique")
    ticks = frame.groupby(["dataset", "person", "rec"]).target.transform("size")
    weights = (1.0 / (domains * people * recs * ticks)).to_numpy()
    np.testing.assert_allclose(weights.sum(), 1)
    return weights


def quantile(values, weights, q):
    supported = np.isfinite(values) & (weights > 0)
    if not supported.any():
        return 0.0
    vs = np.asarray(values)[supported]
    ws = np.asarray(weights)[supported]
    ix = np.argsort(vs, kind="stable")
    cut = q * ws.sum() - 1e-12
    return float(vs[ix[np.searchsorted(ws[ix].cumsum(), cut)]])


def design(frame, center, scale):
    delta = (frame[FEATURES].to_numpy(dtype=float) - center) / scale
    return np.clip(np.where(np.isfinite(delta), delta, 0), -3, 3)


def fit_model(train):
    """Fixed ridge slopes and a median residual intercept; no test-time dataset input."""
    if train.empty or not np.isfinite(train.target).all():
        raise ValueError("Training requires labelled examples")
    w = training_weights(train)
    cols = train[FEATURES].to_numpy(dtype=float).T
    center = np.array([quantile(v, w, .5) for v in cols])
    iqr = np.array([quantile(v, w, .75) - quantile(v, w, .25) for v in cols])
    scale = np.maximum(iqr, 1e-6)
    x = design(train, center, scale)
    y = train.target.to_numpy(dtype=float)
    xc = x - w @ x
    slope = np.linalg.solve((xc.T * w) @ xc + RIDGE * np.eye(len(cols)),
                            xc.T @ (w * (y - w @ y)))
    intercept = quantile(y - x @ slope, w, .5)
    return dict(features=FEATURES, ridge=RIDGE, center=center.tolist(), scale=scale.tolist(),
                slope=slope.tolist(), intercept=intercept, median=quantile(y, w, .5))


def predict(model, frame):
    x = design(frame, np.array(model["center"]), np.array(model["scale"]))
    return np.clip(model["intercept"] + x @ np.array(model["slope"]), 0, 100)


def outer_splits(labelled):
    """Per MCD fold or withheld UBFC1 recording, include all people of the other dataset."""
    for domain, key in [("MCD", "fold"), ("UBFC1", "rec")]:
        dataset = labelled.dataset.eq(domain)
        for value in sorted(labelled.loc[dataset, key].unique()):
            hold = dataset & labelled[key].eq(value)
            train, test = labelled[~hold], labelled[hold]
            if not set(train.person).isdisjoint(test.person):
                raise ValueError(f"{domain} {key} {value} contains overlapping participant keys")
            yield f"{domain}:{value}", train, test


def old_outputs():
    mcd = pd.read_csv(HERE.parent/"r2_public_p4m_20261205/oxygen/native_windows.csv")
    mcd = mcd[mcd.dataset.eq("MCD")]
    ubfc = pd.read_csv(HERE.parent/"ubfc1_current_spo2_20261205/blind.csv")
    ubfc = ubfc.rename(columns={"recording": "rec", "time_s": "end_s"}).assign(dataset="UBFC1")
    old = pd.concat([mcd, ubfc])
    old["end_us"] = np.rint(old.end_s*1e6).astype(int)
    return old[["dataset", "rec", "end_us", "spo2_pct"]].rename(columns={"spo2_pct": "od_reader"})


def compare(frame, target):
    units = frame.groupby("person", sort=True)
    result = {}
    for name in METHODS:
        e = frame[name] - frame[target]
        ae = e.abs().groupby(frame.person).mean()
        model = dict(mae_pp=float(ae.mean()),
                     rmse_pp=float(np.sqrt((e**2).groupby(frame.person).mean().mean())),
                     bias_pp=float(e.groupby(frame.person).mean().mean()))
        if name == "spo2_pct":
            # Paired person/recording bootstrap, conditional on saved OOF predictions.
            rng = np.random.default_rng(20261205)
            samples = rng.integers(0, len(ae), size=(10000,len(ae)))
            model["mae_ci95"] = np.quantile(ae.to_numpy()[samples].mean(axis=1), [.025, .975]).tolist()
            for other in ["od_reader", "within_median", "pooled_median", "fixed98", "fixed97"]:
                comparator = (frame[other] - frame[target]).abs().groupby(frame.person).mean()
                delta = (ae - comparator).to_numpy()[samples].mean(axis=1)
                model["delta_vs_"+other] = float((ae-comparator).mean())
                model["delta_ci95_vs_"+other] = np.quantile(delta, [.025, .975]).tolist()
        result[name] = model
    return {"rows": len(frame), "groups": len(units), "methods": result}


def main():
    all_rows = pd.read_csv(HERE/"public_features.csv")
    if all_rows.duplicated(["dataset", "rec", "end_s"]).any():
        raise ValueError("Duplicate window keys")
    labelled = all_rows[all_rows.dataset.isin(["MCD", "UBFC1"])].copy()
    assert labelled.target.notna().all()
    assert labelled[labelled.dataset.eq("MCD")].groupby("person").fold.nunique().max() == 1
    assert all_rows[all_rows.dataset.eq("UBFC2")].target.isna().all()
    folds = []
    predictions = []
    for split, train, test in outer_splits(labelled):
        test = test.copy()
        domain = test.dataset.iloc[0]
        mixed = fit_model(train)
        inside = fit_model(train[train.dataset.eq(domain)])
        other = fit_model(train[~train.dataset.eq(domain)])
        test["spo2_pct"] = predict(mixed, test)
        test["pooled_median"] = mixed["median"]
        test["within_median"] = inside["median"]
        test["within_ridge"] = predict(inside, test)
        test["other_ridge"] = predict(other, test)
        test["fixed98"] = 98.0
        test["fixed97"] = 97.0
        test["split"] = split
        predictions.append(test)
        folds.append(dict(split=split, train_groups=train.groupby("dataset").person.nunique().to_dict(),
                          test_people=sorted(str(x) for x in test.person.unique()), model=mixed))
    oof = pd.concat(predictions)
    assert len(oof) == len(labelled) and oof.index.is_unique
    oof["end_us"] = np.rint(oof.end_s*1e6).astype(int)
    oof = oof.merge(old_outputs(), on=["dataset", "rec", "end_us"], validate="one_to_one", how="left")
    assert oof[METHODS].notna().all().all()
    deployment = fit_model(labelled)
    ubfc2 = all_rows[all_rows.dataset.eq("UBFC2")].copy()
    ubfc2["spo2_pct"] = predict(deployment, ubfc2)
    ubfc2["split"] = "fit_public_unlabelled_output"
    keep = ["dataset", "person", "rec", "end_s", "split", "target", "session_target", *METHODS]
    both = pd.concat([oof, ubfc2], ignore_index=True).sort_values(["dataset", "rec", "end_s"])
    assert np.isfinite(both.spo2_pct).all()
    both[keep].to_csv(HERE/"public_predictions.csv", index=False)
    by = ["dataset", "person", "rec"]
    assert oof.groupby(by).session_target.nunique().eq(1).all()
    visits = oof.groupby(by, as_index=False)[["session_target", *METHODS]].median()
    visits.to_csv(HERE/"public_sessions.csv", index=False)
    scores = {
        "MCD_sessions": compare(visits[visits.dataset.eq("MCD")], "session_target"),
        "UBFC1_recordings": compare(visits[visits.dataset.eq("UBFC1")], "session_target"),
        "UBFC1_trailing_5s": compare(oof[oof.dataset.eq("UBFC1")], "target"),
        "unscored_UBFC2_updates": len(ubfc2),
    }
    (HERE/"public_scores.json").write_text(json.dumps(scores,indent=2, allow_nan=False))
    (HERE/"public_model.json").write_text(json.dumps(dict(deployment=deployment,folds=folds),indent=2,allow_nan=False))
    for name, result in scores.items():
        if isinstance(result, dict):
            print(name, {k:round(r["mae_pp"],3) for k,r in result["methods"].items()})


if __name__ == "__main__":
    main()
