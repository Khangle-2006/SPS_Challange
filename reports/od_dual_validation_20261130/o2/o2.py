"""Portable SpO2 research readout for timestamped facial oval RGB averages and boxes."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from scipy.signal import detrend
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
R=HERE.parents[1]
OLD=R/"od_joint_research_20261130"
BLOCKS=R/"w2_btc_20261116/export_extracted/blocks"
DEV=R/"round2_research_20261129/DEV_O2.csv"
LEVELS=np.arange(60,101)
NAMES=["base","states","local","blend","adjusted","sensitive"]

def person_weights(ids):
    _,inv,n=np.unique(ids,return_inverse=True,return_counts=True)
    return 1/n[inv]

def trace_features(t,box,color,valid,end):
    t=np.asarray(t,dtype=float)
    box=np.asarray(box,dtype=float)
    color=np.asarray(color,dtype=float)
    valid=(np.asarray(valid).reshape(-1).astype(bool)&np.isfinite(t)&(t<=end+1.e-8)&(t>=end-30)
           &np.isfinite(box).all(1)&np.isfinite(color).all(1)&(color>0).all(1)&(box[:,2:]>box[:,:2]).all(1))
    ts,k=np.unique(t[valid],return_index=True)
    # Aggregate over supported windows only; the final 30 seconds limit memory.
    if len(ts)<20: return np.full(45,np.nan)
    size=np.sqrt(np.prod(box[valid][k,2:]-box[valid][k,:2],axis=1))
    center=(box[valid][k,2:]+box[valid][k,:2])*.5
    x=np.log(color[valid][k].clip(1))
    results=[]
    start=max(0,end-30)
    for s in np.arange(start,end-9.99,5):
        sel=(ts>=s-.10)&(ts<=s+10)
        z=ts[sel]
        if len(z)<20 or z[0]-s>.16 or s+10-z[-1]>.20 or np.diff(z).max()>.5: continue
        xx=np.c_[center[sel]/np.median(size[sel]),np.log(size[sel]),x[sel].mean(1),
                 x[sel,0]-x[sel,1],x[sel,2]-x[sel,1]]
        grid=s+np.arange(150)/15
        obs=np.stack([np.interp(grid,z,a) for a in xx.T],axis=1)
        motions=[]
        for lag in (2,9,30):
            motions.extend(np.log1p(100*np.quantile(abs(obs[lag:]-obs[:-lag]),[.5,.9],axis=0)).ravel())
        # Sensor DC colour / brightness and a blind common pulse peak shape.
        fft=np.fft.rfft(detrend(obs[:,3:],axis=0)*np.hanning(150)[:,None],256,axis=0)
        hz=np.fft.rfftfreq(256,1/15); pulse=(hz>=.7)&(hz<=3)
        power=abs(fft[pulse])**2
        ssum=power.sum(0).clip(1e-11)
        peak=np.argmax((power[:,1:]/ssum[None,1:]).mean(1))
        amplitude=power[peak].clip(1e-11)
        opt=np.r_[hz[pulse][peak],(amplitude/ssum),np.log(amplitude[[1,2]]/amplitude[0])]
        results.append(np.r_[motions,obs[:,3:].mean(0),opt])
    return np.median(results,axis=0) if results else np.full(45,np.nan)

def take_trace(t,boxes,rgb_mean,valid):
    t=np.asarray(t).reshape(-1)
    t=t-t[np.isfinite(t)].min()
    finish=int(np.floor(np.nanmax(t)/5))*5
    ends=[10,finish] if finish>=10 else [np.nanmax(t)]*2
    return np.array([trace_features(t,boxes,rgb_mean,valid,h) for h in ends])

def features_for_file(path):
    with np.load(path,allow_pickle=False) as z:
        return take_trace(z["t"],z["boxes"],z["rgb_mean"],z["valid"])

def train(tr,features):
    y=tr.spo2.to_numpy(); w=person_weights(tr.person)
    observed=np.isfinite(features).any(1)
    center=np.nanmedian(features[observed],axis=0); center=np.nan_to_num(center)
    scale=np.nanpercentile(features[observed],75,axis=0)-np.nanpercentile(features[observed],25,axis=0)
    scale=np.nan_to_num(scale).clip(.015)
    xx=np.where(np.isfinite(features),features,center)
    xx=np.clip((xx-center)/scale,-3,3)
    # Organizer cohort and activity labels only supervise latent states during training.
    # Neither is an input to prediction. Merge the single active Abnormal recording
    # into its clinical acquisition cohort rather than creating an empty state.
    state=np.where(tr.group=="Abnormal",0,np.where(tr.task=="Resting",1,2))
    def weighted_cdf(mask):
        return np.average(y[mask,None]<=LEVELS,axis=0,weights=w[mask])
    cdfs=np.stack([weighted_cdf(state==i) for i in range(3)])
    globalcdf=weighted_cdf(np.ones(len(tr),bool))
    lr=LogisticRegression(C=.18,max_iter=400).fit(xx,state,sample_weight=w)
    tree=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=7,max_features=.65,n_jobs=1,random_state=730).fit(xx,state,sample_weight=w)
    local=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=8,max_features=.60,n_jobs=1,random_state=249).fit(xx,np.c_[y,(y<=92)*7],sample_weight=w)
    posterior=[]
    for j,leaf in enumerate(local.apply(xx).T):
        table=np.tile(globalcdf,(local.estimators_[j].tree_.node_count,1))
        for l in np.unique(leaf):
            iy=leaf==l
            table[l]=(weighted_cdf(iy)*w[iy].sum()+globalcdf*2)/(w[iy].sum()+2)
        posterior.append(table.astype(np.float32))
    return dict(center=center,scale=scale,cdfs=cdfs,globalcdf=globalcdf,lr=lr,tree=tree,local=local,posterior=posterior)

def evaluate_matrix(pack,features):
    unsupported=~np.isfinite(features).any(1)
    x=np.clip(np.nan_to_num((features-pack["center"])/pack["scale"]),-3,3)
    sp=(pack["lr"].predict_proba(x)+pack["tree"].predict_proba(x))*.5
    a=sp@pack["cdfs"]
    b=np.mean([cdf[leaf] for cdf,leaf in zip(pack["posterior"],pack["local"].apply(x).T)],axis=0)
    a[unsupported]=pack["globalcdf"];b[unsupported]=pack["globalcdf"]
    cdf=(a+b)*.5
    def median(c):return LEVELS[np.argmax(c>=.5-1e-12,axis=-1)].astype(float)
    base=np.full(len(x),median(pack["globalcdf"]))
    low=cdf[:,int(92-LEVELS[0])]
    return np.stack([base,median(a),median(b),.5*(median(a)+median(b)),median(cdf)-2*(low>.15),median(cdf)-5*(low>.25)],axis=1),low

def predict_trace(path,model):
    if not isinstance(model,dict): model=joblib.load(model)
    return predict_features(features_for_file(path),model)

def predict_features(x,model):
    out={}
    for i,h in enumerate(["first","last"]):
        v,r=evaluate_matrix(model[h],x[i:i+1])
        out[h]=dict(spo2=float(v[0,NAMES.index(model["chosen"])]),risk=float(r[0]),alert=bool(r[0]>.15),support=bool(np.isfinite(x[i]).any()))
    return out

def stats(df,col,base="o2_gate"):
    per=pd.DataFrame({"person":df.person,"ae":abs(df[col]-df.spo2),"base":abs(df[base]-df.spo2)}).groupby("person").mean()
    diff=(per.ae-per.base).values
    sim=np.random.default_rng(730).integers(len(per),size=(8000,len(per)))
    lo=df[df.spo2<=92]
    lp=(lo[col]-lo.spo2).abs().groupby(lo.person).mean()
    return dict(mae=per.ae.mean(),delta=diff.mean(),ci=np.quantile(diff[sim].mean(1),[.025,.975]).tolist(),low_mae=lp.mean(),tp=int((lo[col]<=92).sum()),fp=int(((df.spo2>92)&(df[col]<=92)).sum()))

def main():
    d=pd.read_csv(DEV)
    assert len(d)==218 and d.person.nunique()==158 and d.groupby("person").fold.nunique().max()==1
    x=np.stack([features_for_file(BLOCKS/(s+".npz")) for s in d.recording])
    rows=[]; model={};report={}
    for i,h in enumerate(["first","last"]):
        tab=d.merge(pd.read_csv(OLD/f"matched_{h}.csv")[["recording","o2_gate"]],on="recording",validate="one_to_one")
        assert d.recording.equals(tab.recording)
        for f in range(5):
            tr=d.fold!=f
            assert set(d.person[tr]).isdisjoint(d.person[~tr])
            v,r=evaluate_matrix(train(d[tr],x[tr,i]),x[~tr,i])
            tab.loc[~tr,NAMES]=v
            tab.loc[~tr,"risk"]=r
        tab["support"]=np.isfinite(x[:,i]).any(1)
        tab["horizon"]=h
        rows.append(tab)
        report[h]={k:stats(tab,k) for k in NAMES+["o2_gate"]}
        model[h]=train(d,x[:,i])
    # Select using a predeclared, person-macro development objective only.
    choice=min(NAMES,key=lambda n:sum(report[h][n]["mae"] for h in ("first","last")))
    model["chosen"]=choice
    joblib.dump(model,HERE/"frozen.joblib",compress=3)
    pred=pd.concat(rows);pred.to_csv(HERE/"dev_predictions.csv",index=False)
    summaries={h:dict(support=int(g.support.sum()),risk_tp=int(((g.risk>.15)&(g.spo2<=92)).sum()),risk_fp=int(((g.risk>.15)&(g.spo2>92)).sum())) for h,g in pred.groupby("horizon")}
    receipt=dict(choice=choice,selection="minimum mean of first/last person-macro OOF MAE of six fixed candidates, tie by order",results=report,summary=summaries,dev_only=True,holdout_reads=0,
                 hashes={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in ("o2.py","frozen.joblib","dev_predictions.csv")})
    (HERE/"freeze.json").write_text(json.dumps(receipt,indent=2))
    checks=[]
    for nm in ("video001","video124"):
        inds=np.flatnonzero(d.recording==nm)[0]
        assert predict_trace(BLOCKS/(nm+".npz"),HERE/"frozen.joblib")==predict_features(x[inds],model)
        checks.append(nm)
    print(choice,{h:{k:round(s["mae"],4) for k,s in r.items()} for h,r in report.items()},summaries,checks,flush=True)

if __name__=="__main__":
    with threadpool_limits(1):
        main()
