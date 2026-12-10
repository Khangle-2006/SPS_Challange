"""Causal multi-region OD estimators. Run dev, blind and score as separate commands."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.special import softmax

from optical import measure, BPM

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
PULSE = R / 'r23_error_lab_20261205/pulse'
OXY = R / 'od_iter_20261201/o2'
HR_METHODS = ['local10', 'local20', 'consensus', 'persistent', 'temporal']
O2_METHODS = ['ridge', 'kernel', 'context', 'quantile', 'offband', 'mixed']
WIN = (10, 20)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(split):
    if split == 'dev':
        pulse = pd.read_csv(PULSE/'dev_pairs.csv', usecols=['recording','person','fold','time','native','truth','final'])
        labels = pd.read_csv(OXY/'readout_dev.csv',usecols=['id','horizon','identity','spo2','fold','person'])
        alias = pd.read_csv(R/'od_dual_validation_20261130/pr/constraint_pairs.csv',
                            usecols=['condition','key','recording']).query("condition == 'native'")
        alias = dict(zip(alias.recording,alias.key.str.removeprefix('BTC_')))
        files = {r:R/'w2_btc_20261116/export_extracted/roi'/f'{i}.npz' for i,r in alias.items()}
        labels['recording'] = labels.id.map(alias)
    else:
        pulse = pd.read_csv(PULSE/'hold_motion_predictions.csv',usecols=['recording','time','native','final'])
        labels = pd.read_csv(OXY/'readout_blind.csv',usecols=['id','horizon','identity'])
        prior = json.loads((R/'submission_round1_20261124/holdout_diagnostics_20261124/PREDICTIONS.json').read_bytes())
        alias = {r['result'].split('/')[0]:r['id'] for r in prior}
        labels['recording'] = labels.id.map(alias)
        cache = R/'od_dual_validation_20261130/live/cache'
        files = {json.loads(p.read_bytes())['id']:p.with_suffix('.npz') for p in cache.glob('item*.json')}
    assert labels.recording.notna().all() and set(labels.recording) == set(pulse.recording)
    return pulse, labels.rename(columns={'identity':'native','spo2':'truth'}),files


def feature_run(split):
    pulse, oxygen, files = inputs(split)
    oxygen_parts = []
    pulse_parts = []
    for rec, ticks in pulse.groupby('recording'):
        labels = oxygen[oxygen.recording.eq(rec)].copy()
        with np.load(files[rec]) as z:
            t, color, face = z['t'], z['rgb'][:,:3], z['face'].astype(bool)
        labels['time'] = np.where(labels.horizon.eq('first'),10,5*np.floor((t[-1]+1e-8)/5))
        ends = np.unique(np.r_[ticks.time.to_numpy(),labels.time.to_numpy()])
        estimates = {(e,n):measure(t,color,face,e,n) for e in ends for n in WIN if n==10 or e>10}
        for e in ends:
            if e<=10: estimates[e,20]=estimates[e,10]
        hr = []
        prior_peak = None
        past = []
        for row in ticks.sort_values('time').itertuples():
            rate = row.native
            z = dict(time=row.time,has10=False,has20=False)
            for n in WIN:
                sample = estimates[row.time,n]
                z['has'+str(n)] = sample is not None
                z['local'+str(n)] = rate
                if sample is None:continue
                logp = sample[0]
                posterior = softmax(logp - .5*((BPM-rate)/10.)**2)
                z['local'+str(n)] = rate + np.clip(.55*(posterior@BPM-rate),-6,6)
            sample = estimates[row.time,20]
            z['consensus'] = z['persistent'] = rate
            current = None
            if sample is not None:
                logp,conc,agree = sample[:3]
                current = BPM[np.argmax(logp)]
                if conc>.23 and agree>=2/3 and abs(current-rate)<30:
                    z['consensus'] = rate+np.clip(.45*(current-rate),-7,7)
                    if prior_peak is not None and abs(current-prior_peak)<7:
                        z['persistent'] = z['consensus']
            prior_peak = current
            z['temporal'] = rate if not past else rate + .25*np.clip(np.median(past[-3:])-rate,-12,12)
            past.append(rate)
            hr.append(z)
        pulse_parts.append(ticks.merge(pd.DataFrame(hr),on='time',validate='one_to_one'))
        for row in labels.itertuples(index=False):
            arr=estimates[row.time,20]
            if arr is None:
                x=np.full(35,np.nan)
            else:
                x=np.r_[arr[3],arr[4],arr[5]]
            assert len(x)==35
            oxygen_parts.append({**row._asdict(),**{f'x{j}':v for j,v in enumerate(x)}})
    return pd.concat(pulse_parts,ignore_index=True),pd.DataFrame(oxygen_parts)


def median(y,w):
    order=np.argsort(y,kind='stable')
    return np.asarray(y)[order][np.searchsorted(np.cumsum(w[order]),w.sum()*.5-1e-10)]


def oxygen_estimates(train,test):
    y = train.truth.to_numpy()
    w = 1/train.groupby('person').recording.transform('size').to_numpy()
    baseline = test.native.to_numpy()
    out = test.copy()
    keys = [f'x{i}' for i in range(35)]
    raw = train[keys].to_numpy()
    center=np.nanmedian(raw,axis=0)
    spread=np.maximum(np.nanpercentile(raw,75,axis=0)-np.nanpercentile(raw,25,axis=0),.02)
    encode = lambda x:np.clip(np.nan_to_num((x-center)/spread),-3,3)
    x,z = encode(raw),encode(test[keys].to_numpy())
    supported = np.isfinite(test.x0)
    for name in O2_METHODS:
        cols = np.arange(14)
        if name=='context':cols=np.arange(28,35)
        if name=='offband':cols=np.arange(14,28)
        if name=='mixed':cols=np.r_[np.arange(14),np.arange(28,35)]
        a = x[:,cols]; b = z[:,cols]
        if name in ['kernel','quantile','context','offband','mixed']:
            dist=np.mean((a[None,:,:]-b[:,None,:])**2,axis=2)
            if name=='quantile':
                # Tail-sensitive Huberization controlled by the local lower half of training outcomes.
                ww = np.exp(-dist/.9)*w[None]
                p = np.array([median(y,v+w*.08) for v in ww])
                m = np.sum(ww*np.maximum(y-94,-6).clip(max=0),axis=1)/np.maximum(ww.sum(1),1e-9)
                p += .5*m
            else:
                ww = np.exp(-dist/.9)*w[None]+.025*w
                p=np.array([median(y,v) for v in ww])
        else:
            # Fit to oxygen references only; the fixed incumbent enters after fitting.
            m=Ridge(alpha=35.).fit(a,np.maximum(y,85),sample_weight=w)
            p=m.predict(b)
        out[name]=np.where(supported,baseline+np.clip(.35*(p-baseline),-2,2),baseline)
    return out


def mae(df,estimate):
    err=(df[estimate]-df.truth).abs()
    person = err.groupby([df.person,df.recording]).mean().groupby(level=0).mean()
    return person


def evaluate(frame,method,mask):
    a=frame.loc[mask]
    new=mae(a,method);old=mae(a,'native')
    delta=(new-old).to_numpy()
    boot=np.random.default_rng(20261205).choice(delta,(10000,len(delta))).mean(1)
    return dict(mae=float(new.mean()),base=float(old.mean()),delta=float(delta.mean()),
                ci=np.quantile(boot,[.025,.975]).tolist(),n=len(a),people=len(new))


def score(frame,family,methods):
    masks = {'first':frame.time.eq(10),'last':frame.final.astype(bool),'all':np.ones(len(frame),bool)} if family=='hr' else {
        'first':frame.horizon.eq('first'),'last':frame.horizon.eq('last'),
        'low':frame.horizon.eq('last')&frame.truth.le(92)}
    return {m:{k:evaluate(frame,m,v) for k,v in masks.items()} for m in methods}


def choice(scores, key):
    ok=[]
    for name,val in scores.items():
        if val['last']['delta'] < -1e-7 and val['first']['delta'] <= 1e-7 and val[key]['delta'] <= 1e-7:
            ok.append(name)
    return min(ok,key=lambda k:scores[k]['last']['mae']) if ok else None


def dev():
    hr, ox = feature_run('dev')
    ox.to_csv(HERE/'oxygen_features_dev.csv',index=False)
    parts=[]
    for (fold,h),te in ox.groupby(['fold','horizon']):
        tr=ox[(ox.fold!=fold)&ox.horizon.eq(h)]
        assert set(tr.person).isdisjoint(te.person)
        parts.append(oxygen_estimates(tr,te))
    oxygen=pd.concat(parts)
    hr.to_csv(HERE/'hr_dev.csv',index=False)
    oxygen.drop(columns=[f'x{i}' for i in range(35)]).to_csv(HERE/'oxygen_dev.csv',index=False)
    scores=dict(hr=score(hr,'hr',HR_METHODS),oxygen=score(oxygen,'oxygen',O2_METHODS))
    winners=dict(hr=choice(scores['hr'],'all'),oxygen=choice(scores['oxygen'],'low'))
    assert abs(scores['hr']['local10']['last']['base']-8.468)<.001
    assert abs(scores['oxygen']['ridge']['last']['base']-2.062)<.001
    lock=dict(winners=winners,scores=scores,hashes={p:sha(HERE/p) for p in [
        'PROTOCOL.md','experiment.py','optical.py','oxygen_features_dev.csv','hr_dev.csv','oxygen_dev.csv']})
    (HERE/'dev_lock.json').write_text(json.dumps(lock,indent=2,allow_nan=False))
    print(winners)
    for fam,sc in scores.items():
        print(fam,[(name,[round(v['mae'],4) for v in obj.values()]) for name,obj in sc.items()])


def blind():
    lock=json.loads((HERE/'dev_lock.json').read_bytes())
    for f,h in lock['hashes'].items():assert sha(HERE/f)==h
    hr,ox=feature_run('hold')
    oxtrain=pd.read_csv(HERE/'oxygen_features_dev.csv')
    targets=[]
    if lock['winners']['hr']:
        sel=lock['winners']['hr']
        out=hr[['recording','time','native','final',sel,'has10','has20']].copy()
        out.to_csv(HERE/'hr_hold_blind.csv',index=False)
        targets.append('hr_hold_blind.csv')
    if lock['winners']['oxygen']:
        sel=lock['winners']['oxygen']
        pred=pd.concat([oxygen_estimates(oxtrain[oxtrain.horizon.eq(h)],g) for h,g in ox.groupby('horizon')])
        out=pred[['recording','id','horizon','time','native',sel]].copy()
        out.to_csv(HERE/'oxygen_hold_blind.csv',index=False)
        targets.append('oxygen_hold_blind.csv')
    (HERE/'hold_seal.json').write_text(json.dumps(dict(dev=sha(HERE/'dev_lock.json'),
        hashes={f:sha(HERE/f) for f in targets}),indent=2))


def hold_score():
    seal=json.loads((HERE/'hold_seal.json').read_bytes())
    assert seal['dev']==sha(HERE/'dev_lock.json')
    lock=json.loads((HERE/'dev_lock.json').read_bytes())
    refs=pd.read_csv(R/'od_dual_validation_20261130/holdout_references.csv')
    scores={}
    for file,h in seal['hashes'].items():
        assert sha(HERE/file)==h
        fam=file.split('_')[0]
        target='pr' if fam=='hr' else 'spo2'
        part = pd.read_csv(HERE/file).merge(refs[['recording','person',target]],on='recording',validate='many_to_one')
        assert part.person.nunique()==41 and part.recording.nunique()==72
        part=part.rename(columns={target:'truth'})
        method=lock['winners'][fam]
        scores[fam]=score(part,fam,[method])
        assert abs(scores[fam][method]['last']['base']-({'hr':8.808,'oxygen':2.079}[fam]))<.001
        part.to_csv(HERE/f'{fam}_hold_scored.csv',index=False)
    (HERE/'hold_scores.json').write_text(json.dumps(scores,indent=2))
    print(scores)


if __name__=='__main__':
    {'dev':dev,'blind':blind,'score':hold_score}[sys.argv[1]]()
