"""Export and run the locked OD optical correction after a completed 20 s prefix."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from experiment import HERE, R, sha
from optical import measure


NAMES = ['native','d1','x0','x1','x4','x5','x6','x28','x29',*[f'x{i}' for i in range(7,14)]]


def export():
    lock=json.loads((HERE/'select_lock.json').read_bytes())
    assert lock['winners']['oxygen']=='conservative_phase'
    assert sha(HERE/'oxygen_features_dev.csv')==lock['hashes']['oxygen_features_dev.csv']
    rows=pd.read_csv(HERE/'oxygen_features_dev.csv')
    primary=rows[rows.horizon.eq('first')].set_index('recording').native
    train=rows[rows.horizon.eq('last')].copy()
    train['d1']=train.native-train.recording.map(primary)
    x=train[NAMES].to_numpy()
    center=np.nanmedian(x,axis=0)
    scale=np.maximum(np.nanpercentile(x,75,axis=0)-np.nanpercentile(x,25,axis=0),.2)
    a=np.column_stack([np.ones(len(train)),np.clip(np.nan_to_num((x-center)/scale),-3,3)])
    w=(1/train.groupby('person').recording.transform('nunique')/
       train.groupby(['person','recording']).time.transform('size')).to_numpy()
    y=(train.truth-train.native).to_numpy()
    beta=np.zeros(a.shape[1]);penalty=np.full(a.shape[1],12.);penalty[0]=6.
    for step in range(12):
        diff=y-a@beta
        weight=w*np.minimum(1,.75/np.maximum(abs(diff),.01))
        beta=np.linalg.solve((a.T*weight)@a+np.diag(penalty),a.T@(weight*y))
    out=dict(columns=NAMES,center=center.tolist(),scale=scale.tolist(),beta=beta.tolist(),
             train_recordings=len(train),train_people=train.person.nunique(),lock=sha(HERE/'select_lock.json'))
    (HERE/'od_oxygen_model.json').write_text(json.dumps(out,indent=2))
    return out


def read(model, times, colors, valid, end, native, native_at_10s):
    """Keep up to 20 s of detected RGB values from brow and cheeks, on the video clock."""
    if end<20:
        return native, False
    measured=measure(times,colors,valid,end,20)
    if measured is None:
        return native, False
    x=np.r_[measured[3],measured[4],measured[5]]
    row=np.r_[native,native-native_at_10s,x[[0,1,4,5,6,28,29,7,8,9,10,11,12,13]]]
    normalized=np.clip(np.nan_to_num((row-np.asarray(model['center']))/np.asarray(model['scale'])),-3,3)
    delta=np.clip(np.r_[1.,normalized]@model['beta'],-.75,.75)
    if native<97:delta=min(delta,0.)
    return float(native+delta),True


def stream():
    model=export()
    updates=pd.read_csv(R/'od_iter_20261201/o2/preview_ticks.csv',usecols=['slot','time','incumbent'])
    bridge=json.loads((R/'submission_round1_20261124/holdout_diagnostics_20261124/PREDICTIONS.json').read_bytes())
    ids={r['result'].split('/')[0]:r['id'] for r in bridge}
    updates['recording']=updates.slot.map(ids)
    assert len(updates)==337 and updates.recording.nunique()==72
    sealed=pd.read_csv(HERE/'select_oxygen_blind.csv')
    cache=R/'od_dual_validation_20261130/live/cache'
    sources={json.loads(f.read_bytes())['id']:f.with_suffix('.npz') for f in cache.glob('item*.json')}
    out=[]
    for rec,group in updates.groupby('recording'):
        with np.load(sources[rec]) as v:
            t,rgb,ok=v['t'],v['rgb'],v['face'].astype(bool)
        first=float(group[group.time.eq(10)].incumbent.item())
        for r in group.sort_values('time').itertuples():
            arrived=t<=r.time
            start=time.perf_counter()
            y,sup=read(model,t[arrived],rgb[arrived],ok[arrived],r.time,r.incumbent,first)
            ms=1000*(time.perf_counter()-start)
            check,_=read(model,t,rgb,ok,r.time,r.incumbent,first)
            assert abs(y-check)<1e-10
            out.append(dict(recording=rec,time=r.time,native=r.incumbent,candidate=y,supported=sup,postprocess_ms=ms))
    frame=pd.DataFrame(out)
    for h in ['first','last']:
        g=frame.sort_values('time').groupby('recording').nth(0 if h=='first' else -1)
        test=g.merge(sealed[sealed.horizon==h],on=['recording','time'],validate='one_to_one')
        assert len(test)==72
        np.testing.assert_allclose(test.candidate,test.conservative_phase,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(test.native_x,test.native_y)
    frame.to_csv(HERE/'oxygen_all_updates_blind.csv',index=False)
    seal=dict(model=sha(HERE/'od_oxygen_model.json'),outputs=sha(HERE/'oxygen_all_updates_blind.csv'),
              first_and_last_agreement=144,causality_agreement=337)
    (HERE/'stream_verification.json').write_text(json.dumps(seal,indent=2))


def evaluate():
    from experiment import evaluate as metrics
    seal=json.loads((HERE/'stream_verification.json').read_bytes())
    assert sha(HERE/'oxygen_all_updates_blind.csv')==seal['outputs']
    d=pd.read_csv(HERE/'oxygen_all_updates_blind.csv')
    refs=pd.read_csv(R/'od_dual_validation_20261130/holdout_references.csv',usecols=['recording','person','spo2'])
    d=d.merge(refs,on='recording',validate='m:1').rename(columns={'spo2':'truth'})
    timings=d[d.supported].postprocess_ms
    scores=dict(all=metrics(d,'candidate',d.time>0),low=metrics(d,'candidate',d.truth<=92),
                adjusted=int(d.supported.sum()),postprocess_median_ms=float(timings.median()),
                postprocess_p95_ms=float(timings.quantile(.95)))
    (HERE/'stream_scores.json').write_text(json.dumps(scores,indent=2))
    print(scores)


if __name__=='__main__':
    import sys
    {'stream':stream,'score':evaluate}[sys.argv[1]]()
