"""Extract label-free features from native OD holdout files where the originals reside."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/hdd1t/khangle/facevitals_backup_20261112/p100_samsung/datasets/FaceVitals_BTC_20261107')
INDICES=[[109,10,338,337,151,108],[50,101,205,187,123],[280,330,425,411,352]]
OVAL=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]

def features(frame,points):
    rgb=np.full((3,3),np.nan,dtype=np.float32)
    pixels=np.zeros(3,np.int32);areas=pixels.copy()
    box=np.full(4,np.nan,np.float32)
    full=np.full(3,np.nan,np.float32)
    full_box=np.zeros(4,np.int32)
    if points is None: return rgb,pixels,areas,box,full,full_box
    height,width=frame.shape[:2]
    box=np.r_[points.min(0),points.max(0)]
    for j,indices in enumerate([*INDICES,OVAL]):
        p=points[indices]
        if j<3: p=.88*p+.12*p.mean(0)
        p=np.rint(p).astype(np.int32)
        lo=np.maximum(p.min(0),0);hi=np.minimum(p.max(0)+1,[width,height])
        if np.any(hi<=lo):continue
        patch=frame[lo[1]:hi[1],lo[0]:hi[0]]
        mask=np.zeros(patch.shape[:2],np.uint8)
        pts=p-lo
        if j==3:pts=cv2.convexHull(pts.astype(np.int32))
        cv2.fillPoly(mask,[pts],255)
        area=cv2.countNonZero(mask)
        if j<3:
            ycc=cv2.cvtColor(patch,cv2.COLOR_RGB2YCrCb)
            skin=cv2.inRange(ycc,(0,133,77),(255,173,127))
            valid=cv2.bitwise_and(mask,cv2.bitwise_and(skin,cv2.inRange(patch,(11,11,11),(249,249,249))))
            n=cv2.countNonZero(valid);pixels[j]=n;areas[j]=area
            if n>=max(25,.05*area):rgb[j]=cv2.mean(patch,mask=valid)[:3]
        elif area>=16:
            oval=cv2.resize(cv2.bitwise_and(patch,patch,mask=mask),(36,36),interpolation=cv2.INTER_AREA)
            full=oval.reshape(6,6,6,6,3).mean((1,3),dtype=np.float32).astype(float).mean((0,1))
            full_box=np.r_[lo,hi]
    return rgb,pixels,areas,box,full,full_box


def worker(item):
    import mediapipe as mp
    if mp.__version__!='0.10.21':raise RuntimeError('MediaPipe version mismatch')
    cv2.setNumThreads(1)
    i,r=item
    key=r['id'];p=ROOT/r['path']
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out=HERE/'cache'/f'item{i:03}.npz'
    receipt=out.with_suffix('.json')
    if out.exists() and receipt.exists():
        old=json.loads(receipt.read_bytes())
        assert old['source_code_sha256']==code and old['id']==key and old['cache_sha256']==hashlib.sha256(out.read_bytes()).hexdigest()
        return old
    tick=time.perf_counter()
    ff=json.loads(subprocess.check_output(['ffprobe','-v','error','-threads','1','-select_streams','v:0','-show_streams','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(p)]))
    ts=np.array([float(v['best_effort_timestamp_time']) for v in ff['frames']]);ts-=ts[0]
    assert np.isfinite(ts).all() and np.diff(ts).min()>0
    s=ff['streams'][0];w,h=int(s['width']),int(s['height']);rotation=next((float(v['rotation']) for v in s.get('side_data_list',[]) if 'rotation' in v),0)
    if abs(rotation)%180==90:w,h=h,w
    hdr=s.get('color_transfer') in ('arib-std-b67','smpte2084')
    vf='zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0:peak=10,zscale=t=bt709:m=bt709:r=full,format=rgb24' if hdr else 'format=rgb24'
    cmd=['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(p),'-map','0:v:0','-an','-sn','-dn','-filter_threads','1','-vf',vf,'-vsync','0','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    rows=[];face=[];same=True;previous=None
    graph=mp.solutions.face_mesh.FaceMesh(static_image_mode=False,max_num_faces=1,refine_landmarks=False,min_detection_confidence=.5,min_tracking_confidence=.5)
    try:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE) as dec:
            for t in ts:
                raw=dec.stdout.read(h*w*3)
                if len(raw)!=h*w*3:raise ValueError(f'Truncated frame {len(rows)}: {p.name}')
                if same and previous is not None and previous!=raw:same=False
                previous=raw if same else None
                frame=np.frombuffer(raw,np.uint8).reshape(h,w,3)
                result=graph.process(frame)
                points=None
                if result.multi_face_landmarks:
                    points=np.asarray([[v.x*w,v.y*h] for v in result.multi_face_landmarks[0].landmark],float)
                rows.append(features(frame,points));face.append(points is not None)
            assert not dec.stdout.read(1) and dec.wait()==0
    finally:graph.close()
    rgb,pixels,areas,box,oval,full_box=map(np.asarray,zip(*rows))
    temp=out.with_suffix('.part')
    with temp.open('wb') as f:np.savez_compressed(f,t=ts,rgb=rgb,pixels=pixels,areas=areas,boxes=box,rgb_mean=oval,oval_boxes=full_box,face=face,valid=np.isfinite(oval).all(1),width=w,height=h)
    temp.replace(out)
    report=dict(id=key,item=i,source_code_sha256=code,cache_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),frames=len(ts),detected=int(np.sum(face)),pts_min=0.,pts_end=float(ts[-1]),static=bool(same),width=w,height=h,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),seconds=time.perf_counter()-tick)
    receipt.write_text(json.dumps(report))
    return report

def init():
    import multiprocessing
    cpu=sorted(os.sched_getaffinity(0))
    idx=(multiprocessing.current_process()._identity[0]-1)%6
    os.sched_setaffinity(0,cpu[idx::6][:5])
    os.nice(5)

def main():
    (HERE/'cache').mkdir(exist_ok=True)
    records=json.loads((HERE/'input.json').read_bytes())
    with ProcessPoolExecutor(max_workers=6,initializer=init) as pool:
        futures={pool.submit(worker,x):x[0] for x in enumerate(records)}
        for f in as_completed(futures):
            try:
                v=f.result();print(v['item'],v['frames'],v['detected'],round(v['seconds'],2),flush=True)
            except Exception as ex:print('FAIL',futures[f],str(ex),flush=True);raise
    (HERE/'COMPLETE.json').write_text(json.dumps(dict(count=len(records))))
if __name__=='__main__':main()
