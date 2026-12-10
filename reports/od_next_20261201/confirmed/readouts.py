"""Two prespecified readouts. Freeze predictions on both splits before scoring.

Round 1: retain native family correction; let three-render extrapolation
adjust it only in the direction supported by both streaming endpoints.
SpO2: midpoint of first and current unless the current low warning is active.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "od_dual_validation_20261130"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oxygen_value(first, current, current_warn):
    return np.where(current_warn, current, (first + current) / 2)


def predictions(split):
    dev = split == "dev"
    pulse_path = BASE / "views" / ("dev.csv" if dev else "hold_blind.csv")
    key = "recording" if dev else "id"
    columns = ["joint", "correlated_family_guard", "fallback", "robust", "c4_vga", "c6_us1", "split10"]
    pulse = pd.read_csv(pulse_path, usecols=[key, *columns]).rename(columns={key:"recording"})
    ticks = pd.read_csv(BASE/"live"/f"cnn_quality_{split}.csv",usecols=["recording","time","warm_gated"])
    timing = ticks.sort_values(["recording","time"]).groupby("recording").warm_gated.agg(["first","last"])
    pulse = pulse.merge(timing,on="recording", validate="one_to_one")
    anchor = pulse.correlated_family_guard
    step = (pulse.robust - pulse.joint).where(~pulse.fallback & pulse[columns[-3:]].notna().all(axis=1),0)
    nearer = np.minimum((pulse["first"]-anchor)*np.sign(step), (pulse["last"]-anchor)*np.sign(step))
    confirmed_step = np.sign(step)*np.minimum(np.maximum(nearer,0),abs(step))
    pulse["new"] = anchor + confirmed_step
    pulse["base"] = anchor
    pulse["ungated"] = anchor + step
    assert pulse.base.isna().equals(pulse.new.isna())
    pulse = pulse[["recording","base","new","ungated"]]

    oxygen_path = BASE/"tail"/("dev.csv" if dev else "hold_blind.csv")
    key = "recording" if dev else "slot"
    oxy = pd.read_csv(oxygen_path,usecols=[key,"horizon","estimate","warn"])
    values = oxy.pivot(index=key,columns="horizon",values="estimate")
    assert values[["first","last"]].notna().all().all()
    warning = oxy.pivot(index=key,columns="horizon",values="warn")
    values["new"] = oxygen_value(values["first"],values["last"],warning["last"])
    values["ungated"] = (values["first"] + values["last"])/2
    values["warn"] = warning["last"]
    oxygen = values.rename(columns={"last":"base"}).reset_index()
    return {"r1":pulse, "o2":oxygen}


def compare(frame, mask=None):
    scored = frame if mask is None else frame[mask]
    d=scored.dropna(subset=["base","new"])
    errors=d[["base","new","ungated"]].sub(d.truth,axis=0).abs().groupby(d.person).mean()
    change=(errors.new-errors.base).to_numpy()
    draws=np.random.default_rng(20261201).choice(change,(10000,len(errors))).mean(axis=1)
    return dict(records=len(d), people=len(errors), mae=errors.mean().to_dict(),
                delta=change.mean(), ci95=np.quantile(draws,[.025,.975]).tolist(),
                changed=int(((d.new-d.base).abs()>1e-8).sum()))


def run():
    files={}
    for split in ("dev","hold"):
        for endpoint,frame in predictions(split).items():
            path=HERE/f"{split}_{endpoint}.csv"
            frame.to_csv(path,index=False)
            files[path.name]=sha(path)
    (HERE/"seal.json").write_text(json.dumps(dict(code=sha(Path(__file__)),files=files),indent=2))
    result={}
    for split in ("dev","hold"):
        for endpoint in ("r1","o2"):
            d=pd.read_csv(HERE/f"{split}_{endpoint}.csv")
            key="slot" if (split,endpoint)==("hold","o2") else "recording"
            if split=="dev" and endpoint=="r1":
                refs=pd.read_csv(BASE/"pr/dev.csv",usecols=["key","truth","person"]).rename(columns={"key":"recording"})
            elif split=="dev":
                refs=pd.read_csv(BASE/"tail/dev.csv",usecols=["recording","spo2","person"]).drop_duplicates().rename(columns={"spo2":"truth"})
            else:
                target="pr" if endpoint=="r1" else "spo2"
                path=BASE/"holdout_references.csv"
                assert sha(path)==json.loads((BASE/"reference_audit.json").read_text())["reference_csv_sha256"]
                refs=pd.read_csv(path,usecols=[key,target,"person"]).rename(columns={target:"truth"})
            assert set(d[key])==set(refs[key])
            df=d.merge(refs,on=key,validate="one_to_one")
            scores={"all":compare(df)}
            if endpoint=="o2":
                low=df.truth<=92
                scores.update(low=compare(df,low),warnings_tp=int((df.warn & low).sum()),
                              warnings_fp=int((df.warn & ~low).sum()),numeric_tp=int(((df.new<=92) & low).sum()))
            else:
                scores.update(low=compare(df,df.truth<70),high=compare(df,df.truth>=100))
            result[f"{split}_{endpoint}"]=scores
    (HERE/"scores.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    for key,s in result.items():
        print(key,s["all"],"low",s["low"]["mae"])


if __name__=="__main__":
    run()
