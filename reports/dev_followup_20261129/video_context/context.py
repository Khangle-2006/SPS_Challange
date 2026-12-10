"""OOF estimate of activity-related oxygen saturation using only observed movement at inference."""
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1]
DEV = REPORTS / "round2_research_20261129"
EXPORT = REPORTS / "w2_btc_20261116/export_extracted/roi"
GRID = np.arange(100) / 10
NAMES = ["speed_med", "speed_q90", "scale_change", "excursion", "luma", "chrom_rg", "chrom_bg"]


def features(z, prefix):
    t, box, rgb = z["t"], z["boxes"].astype(float), z["rgb"][:, :3].astype(float)
    start = t[np.isfinite(t)].min()
    keep = (z["face"] & np.isfinite(t) & np.isfinite(box).all(axis=1)
            & (box[:, 2:] > box[:, :2]).all(axis=1) & (z["pixels"][:, :3] > 0).all(axis=1)
            & np.isfinite(rgb).all(axis=(1, 2)) & (rgb > 0).all(axis=(1, 2)))
    if prefix:
        keep &= t <= start + 10. + 1e-8
    ts, first = np.unique(t[keep], return_index=True)
    data = np.column_stack([box[keep][first], rgb[keep][first].mean(axis=1)])
    rows = []
    # Begin the annotation-free read at video time zero, rather than after face first appears.
    for s in np.arange(start, ts[-1] - GRID[-1] + 1.e-7, 10.) if len(ts) > 1 else []:
        query = s + GRID
        if query[0] < ts[0] or query[-1] > ts[-1]:
            continue
        a, b = max(0, np.searchsorted(ts, query[0], side="right")-1), np.searchsorted(ts, query[-1])+1
        if len(ts[a:b]) < 2 or np.diff(ts[a:b]).max() > .30:
            continue
        v = np.array([np.interp(query, ts[a:b], c) for c in data[a:b].T]).T
        midpoint = .5*(v[:, 2:4] + v[:, :2])
        size = np.sqrt((v[:, 2:4]-v[:, :2]).prod(axis=1)).clip(1.)
        speed = np.linalg.norm(np.diff(midpoint, axis=0), axis=1)/size[:-1]
        excursion = np.linalg.norm(np.diff(np.percentile(midpoint,[10,90],axis=0),axis=0))/np.median(size)
        mean_rgb = v[:, 4:7]
        logrgb = np.log(mean_rgb)
        tones = np.c_[np.log(mean_rgb.mean(1)), logrgb[:,0]-logrgb[:,1], logrgb[:,2]-logrgb[:,1]]
        rows.append([np.median(speed), np.percentile(speed,90),
                     np.percentile(abs(np.diff(np.log(size))),75),excursion,
                     *np.percentile(abs(np.diff(tones,axis=0)),75,axis=0)])
    return len(rows), np.median(rows,axis=0) if rows else np.full(len(NAMES),np.nan)


def extract():
    rows = []
    for p in sorted(EXPORT.glob("video*.npz")):
        with np.load(p) as z:
            for h in ["full", "prefix"]:
                n, a = features(z,h=="prefix")
                rows.append(dict(recording=p.stem, horizon=h, n_win=n, **dict(zip(NAMES,a))))
    return pd.DataFrame(rows)


def weights(person):
    return 1. / person.map(person.value_counts()).to_numpy()


def median(d):
    s = d.sort_values("spo2")
    w = weights(s.person)
    return float(s.spo2.iloc[np.searchsorted(w.cumsum(),w.sum()/2)])


def fit_predict(tr, te):
    fit = tr.dropna(subset=NAMES)
    w = weights(fit.person)
    x = fit[NAMES].to_numpy()
    mu = np.average(x,axis=0,weights=w)
    sd = np.sqrt(np.average((x-mu)**2,axis=0,weights=w)).clip(1e-9)
    model = LogisticRegression(C=1,max_iter=1000)
    model.fit(np.clip((x-mu)/sd,-4,4),fit.active,sample_weight=w)
    support = te.n_win.to_numpy()>0
    probability = np.full(len(te), np.average(tr.active,weights=weights(tr.person)))
    probability[support] = model.predict_proba(np.clip((te.loc[support,NAMES].to_numpy()-mu)/sd,-4,4))[:,1]
    base = median(tr)
    rest,active = median(tr[~tr.active]), median(tr[tr.active])
    blend = np.where(support,rest+(active-rest)*probability,base)
    hard = np.where(support,np.where(probability>.5,active,rest),base)
    return pd.DataFrame(dict(p_active=probability, blend=blend, hard=hard, prior=base,
                             activity=np.where(te.active,active,rest)),index=te.index)


def stats(d,a,b):
    ma=(d[a]-d.spo2).abs().groupby(d.person).mean().to_numpy()
    mb=(d[b]-d.spo2).abs().groupby(d.person).mean().to_numpy()
    delta=ma-mb
    draws=np.random.default_rng(0).integers(len(ma),size=(10000,len(ma)))
    return dict(mae=float(ma.mean()), baseline_mae=float(mb.mean()), delta=float(delta.mean()),
                ci95=np.percentile(delta[draws].mean(axis=1),[2.5,97.5]).tolist())


def main():
    x=extract()
    x.to_csv(HERE/"FEATURES.csv",index=False)
    truth=pd.read_csv(DEV/"DEV_O2.csv")
    assert len(truth)==218 and truth.person.nunique()==158 and truth.groupby("person").fold.nunique().max()==1
    old=pd.read_csv(DEV/"stream/optics_oof.csv")[["recording","person","fold","spo2","o2_first","o2_final"]]
    old_activity=pd.read_csv(DEV/"optical_transfer/joint_predictions.csv",usecols=["case","activity"]).set_index("case")
    outputs, scores=[],{}
    for h,g in x.groupby("horizon"):
        d=truth.merge(g,on="recording",validate="one_to_one").merge(old,on=["recording","person","fold","spo2"],validate="one_to_one")
        assert len(d)==218
        d["active"]=d.task!="Resting"
        pieces=[]
        for f in sorted(d.fold.unique()):
            tr,te=d[d.fold!=f],d[d.fold==f]
            assert set(tr.person).isdisjoint(te.person)
            pieces.append(fit_predict(tr,te))
        d=d.join(pd.concat(pieces))
        assert np.isfinite(d[["blend","hard","prior","activity","p_active"]]).all().all()
        np.testing.assert_array_equal(d.activity,old_activity.loc[d.recording].activity)
        d["stream"]=d.o2_first if h=="prefix" else d.o2_final
        w=weights(d.person)
        metrics=dict(activity_auroc=roc_auc_score(d.active,d.p_active,sample_weight=w),
                     activity_balanced_accuracy=balanced_accuracy_score(d.active,d.p_active>.5,sample_weight=w),
                     activity_brier=float(np.average((d.p_active-d.active.astype(float))**2,weights=w)))
        for n,sub in [("all",d),("le92",d[d.spo2<=92])]:
            metrics[n]=dict(videos=len(sub), people=sub.person.nunique(), support=int((sub.n_win>0).sum()),
                            comparisons={a+"_vs_"+b:stats(sub,a,b) for a in ["blend","hard"]
                                         for b in ["prior","activity","stream"]})
        scores[h]=metrics
        outputs.append(d)
    pd.concat(outputs).to_csv(HERE/"OOF.csv",index=False)
    out=dict(protocol_sha256=hashlib.sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(), horizons=scores)
    (HERE/"RESULTS.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
    for h,m in scores.items():
        print(h,m["activity_auroc"],m["activity_balanced_accuracy"],m["all"]["support"],
              m["all"]["comparisons"],m["le92"]["comparisons"]["blend_vs_activity"])


if __name__=="__main__":
    with threadpool_limits(1):
        main()
