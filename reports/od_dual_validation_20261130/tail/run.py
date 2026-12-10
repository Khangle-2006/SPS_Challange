"""Group-cross-calibrated warning and median estimate for the rare low-oxygen subset."""
from pathlib import Path
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "o2"))
from o2 import BLOCKS, features_for_file, person_weights


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weighted_quantile(x, w, quantile):
    ix = np.argsort(x, kind="stable")
    cum = np.cumsum(w[ix])
    return float(x[ix[np.searchsorted(cum, quantile*cum[-1])]])


def fit_head(x, g):
    low = g.spo2.to_numpy() <= 92
    w = person_weights(g.person)
    for positive in [False, True]:
        w[low == positive] *= len(w) / (2 * w[low == positive].sum())
    center = np.nanmedian(x, axis=0)
    scale = np.maximum(np.nanpercentile(x, 75, axis=0)-np.nanpercentile(x, 25, axis=0), .03)
    x = np.clip(np.nan_to_num((x-center)/scale), -3, 3)
    linear = LogisticRegression(C=.08, max_iter=400).fit(x, low, sample_weight=w)
    tree = ExtraTreesClassifier(n_estimators=80, min_samples_leaf=7, max_features=.5, random_state=52, n_jobs=1).fit(x, low, sample_weight=w)
    return center, scale, linear, tree


def apply_head(head, x):
    center, scale, linear, tree = head
    x = np.clip(np.nan_to_num((x-center)/scale), -3, 3)
    return .5*(linear.predict_proba(x)[:,1]+tree.predict_proba(x)[:,1])


def calibrate(x, g):
    low = g.spo2.to_numpy() <= 92
    score = np.full(len(g), np.nan)
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=81)
    for tr, va in inner.split(x, low, groups=g.person):
        assert set(g.person.iloc[tr]).isdisjoint(g.person.iloc[va])
        score[va] = apply_head(fit_head(x[tr], g.iloc[tr]), x[va])
    assert np.isfinite(score).all()
    cutoff = weighted_quantile(score[~low], person_weights(g.person[~low]), .95)
    alerted = g.loc[score>cutoff]
    value = None if alerted.person.nunique()<5 else weighted_quantile(alerted.spo2.to_numpy(), person_weights(alerted.person), .5)
    return fit_head(x,g), cutoff, value


def predict(pack, x, initial):
    head, cutoff, value = pack
    score = apply_head(head,x)
    warn = (score>cutoff)&np.isfinite(x).any(1)
    return score, warn, np.where(warn,value,initial).astype(float) if value is not None else initial.copy()


def metrics(d):
    result = {}
    for h,g in d.groupby("horizon"):
        low = g.spo2.le(92)
        e = (g.estimate-g.spo2).abs()
        diff = (e - (g.initial-g.spo2).abs()).groupby(g.person).mean().to_numpy()
        boot = np.random.default_rng(52).choice(diff, (10000,len(diff))).mean(1)
        result[h] = dict(records=len(g), people=g.person.nunique(), low=int(low.sum()),
                         tp=int((low&g.warn).sum()), fp=int((~low&g.warn).sum()),
                         numeric_tp=int((low&g.estimate.le(92)).sum()), numeric_fp=int((~low&g.estimate.le(92)).sum()),
                         mae=e.groupby(g.person).mean().mean(), low_mae=e[low].groupby(g.person[low]).mean().mean(),
                         change=diff.mean(), ci=np.quantile(boot,[.025,.975]).tolist())
    return result


def dev():
    d = pd.read_csv(BASE/"o2/portable_dev.csv")
    assert d.groupby("person").fold.nunique().max() == 1
    ids = sorted(d.recording.unique())
    x = np.stack([features_for_file(BLOCKS/(s+".npz")) for s in ids])
    models, out = {}, []
    for j,h in enumerate(["first","last"]):
        g = d[d.horizon==h].set_index("recording").loc[ids].reset_index().copy()
        g["initial"] = g.gated_states
        for f in sorted(g.fold.unique()):
            tr, va = np.where(g.fold!=f)[0], np.where(g.fold==f)[0]
            p = calibrate(x[tr,j],g.iloc[tr])
            z = g.iloc[va].copy()
            z["risk"],z["warn"],z["estimate"] = predict(p,x[va,j],z.initial)
            out.append(z)
        models[h] = calibrate(x[:,j],g)
    m = pd.concat(out,ignore_index=True)
    fn = HERE/"model.joblib"
    joblib.dump(models,fn,compress=3)
    m.to_csv(HERE/"dev.csv",index=False)
    lock = {"files":{i.name:digest(i) for i in [Path(__file__),HERE/"PROTOCOL.md",fn,HERE/"dev.csv"]},
            "thresholds":{h:p[1:] for h,p in models.items()}, "dev":metrics(m)}
    (HERE/"LOCK.json").write_text(json.dumps(lock,indent=2,allow_nan=False))
    print(lock["dev"])


def hold():
    lock = json.loads((HERE/"LOCK.json").read_bytes())
    assert all(digest(HERE/f)==v for f,v in lock["files"].items())
    models = joblib.load(HERE/"model.joblib")
    src = BASE/"o2/holdout_blind.csv"
    assert digest(src) == json.loads((BASE/"o2/holdout_blind_hash.json").read_bytes())["prediction_sha256"]
    d = pd.read_csv(src)
    ids = sorted(d.slot.unique())
    x = np.stack([features_for_file(BASE.parent/"post_s1_improvement/inputs_private"/(s+"_trace.npz")) for s in ids])
    out = []
    for j,h in enumerate(["first","last"]):
        g = d[d.horizon==h].set_index("slot").loc[ids].reset_index().copy()
        g["initial"] = g.primary
        g["tail_score"],g["warn"],g["estimate"] = predict(models[h],x[:,j],g.initial)
        out.append(g)
    path = HERE/"hold_blind.csv"
    pd.concat(out).to_csv(path,index=False)
    (HERE/"SEAL.json").write_text(json.dumps(dict(predictions=digest(path),model=digest(HERE/"model.joblib")),indent=2))
    ref = BASE/"holdout_references.csv"
    assert digest(ref)==json.loads((BASE/"reference_audit.json").read_bytes())["reference_csv_sha256"]
    m = pd.read_csv(path).merge(pd.read_csv(ref)[["person","slot","spo2"]],on="slot",validate="many_to_one")
    assert len(m)==144 and m.person.nunique()==41
    m.to_csv(HERE/"hold_scored.csv",index=False)
    result = metrics(m)
    (HERE/"hold_scores.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__ == "__main__":
    with threadpool_limits(1):
        {"dev":dev,"hold":hold}[sys.argv[1]]()
