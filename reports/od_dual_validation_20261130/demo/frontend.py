"""Causal RGB decoding and one shared Face Mesh pass; can run independently of the prediction runtime."""
import argparse
import base64
from collections import deque
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import cv2
import gzip
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("native_region_geometry",HERE.parent/"live/extract.py")
geom=importlib.util.module_from_spec(spec)
spec.loader.exec_module(geom)
def ffmpeg_executable(value):
    if value:return str(value)
    system=shutil.which("ffmpeg")
    if system:return system
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()

def frames(path,exe):
    metadata=subprocess.run([exe,"-hide_banner","-i",str(path)],capture_output=True,text=True,errors="replace").stderr
    if "Video:" not in metadata:raise ValueError("No decodable video stream: "+metadata[-300:])
    video=next(line for line in metadata.splitlines() if "Video:" in line)
    hdr=any(x in video for x in ("arib-std-b67","smpte2084"))
    to_rgb=("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0:peak=10,zscale=t=bt709:m=bt709:r=full,format=rgb24" if hdr else "format=rgb24")
    cmd=[exe,"-hide_banner","-nostdin","-nostats","-loglevel","info","-threads","1","-i",str(path),
         "-map","0:v:0","-an","-sn","-dn","-filter_threads","1","-vf",to_rgb+",showinfo=checksum=0",
         "-vsync","0","-threads","1","-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
    q=queue.Queue()
    tail=deque(maxlen=12)
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
        def timestamps():
            tb=None
            try:
                for raw in proc.stderr:
                    line=raw.decode(errors="replace");tail.append(line.strip())
                    m=re.search(r"config in time_base:\s*(\d+)/(\d+)",line)
                    if m:tb=Fraction(int(m[1]),int(m[2]))
                    info=re.search(r"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:.*?\bs:(\d+)x(\d+)\s",line)
                    if info and tb is not None:q.put((int(info[1])*tb,int(info[2]),int(info[3])))
            finally:q.put(None)
        reader=threading.Thread(target=timestamps,daemon=True)
        reader.start()
        first=None; previous=None
        try:
            while True:
                item=q.get(timeout=60)
                if item is None:break
                timestamp,w,h=item
                raw=proc.stdout.read(w*h*3)
                if len(raw)!=w*h*3:raise RuntimeError("Incomplete RGB frame from FFmpeg")
                if first is None:first=timestamp
                # Original cache uses ffprobe best_effort_timestamp_time, rounded
                # to six decimals before subtracting the clip's first timestamp.
                at=round(float(timestamp),6)-round(float(first),6)
                if previous is not None and at<=previous: raise ValueError("Nonincreasing source timestamps")
                previous=at
                yield at,np.frombuffer(raw,np.uint8).reshape(h,w,3)
            if proc.wait()!=0 or first is None:raise RuntimeError("FFmpeg failed: "+" ".join(tail))
        finally:
            if proc.poll() is None:proc.kill()
            reader.join(timeout=2)

def spatial_crop(frame,landmarks):
    """Reproduce the public training crop from the landmarks already collected."""
    empty=np.zeros((36,36,3),np.uint8)
    if landmarks is None:return empty
    pts=np.rint(landmarks[geom.OVAL].astype(np.float32)).astype(np.int32)
    low=np.maximum(pts.min(0),0)
    high=np.minimum(pts.max(0)+1,frame.shape[1::-1])
    if np.any(high<=low):return empty
    x,y=low;u,v=high
    region=frame[y:v,x:u].copy()
    mask=np.zeros(region.shape[:2],np.uint8)
    cv2.fillPoly(mask,[cv2.convexHull(pts-low)],1)
    if cv2.countNonZero(mask)<16:return empty
    region[mask==0]=0
    return cv2.resize(region,(36,36),interpolation=cv2.INTER_AREA)

def samples(path,ffmpeg=None,with_crops=False,pace_start=None):
    local=HERE.parents[2]/"tmp/stream_mp_lib"
    if local.is_dir():sys.path.insert(0,str(local))
    import mediapipe as mp
    if mp.__version__!="0.10.21":raise RuntimeError("MediaPipe 0.10.21 is required")
    cv2.setNumThreads(1)
    graph=mp.solutions.face_mesh.FaceMesh(static_image_mode=False,max_num_faces=1,refine_landmarks=False,
        min_detection_confidence=.5,min_tracking_confidence=.5)
    try:
        for at,frame in frames(path,ffmpeg_executable(ffmpeg)):
            if pace_start is not None:
                time.sleep(max(0.,pace_start+at-time.perf_counter()))
            h,w=frame.shape[:2]
            face=graph.process(frame)
            lm=None
            if face.multi_face_landmarks:lm=np.asarray([[pt.x*w,pt.y*h] for pt in face.multi_face_landmarks[0].landmark])
            rgb,pixels,_,box,oval,obox=geom.features(frame,lm)
            ok=bool(lm is not None and (pixels>0).all() and np.isfinite(rgb).all())
            observed=(rgb,box,ok,oval,obox,bool(np.isfinite(oval).all()))
            if with_crops:observed=observed+(spatial_crop(frame,lm),)
            yield at,w*h,observed
    finally:graph.close()

def read_saved(path,with_crops=False):
    fn=gzip.open if str(path).endswith(".gz") else open
    with fn(path,"rt") as f:
        for line in f:
            at,size,rgb,bbox,valid,oval,obox,oval_ok,*extra=json.loads(line)
            obs=(np.asarray(rgb,dtype=np.float32),np.asarray(bbox,dtype=float),valid,np.asarray(oval,dtype=float),np.asarray(obox),oval_ok)
            if with_crops:
                if len(extra)!=1:raise ValueError("Recreate the saved feature stream using frontend.py --with-crops")
                crop=np.frombuffer(base64.b64decode(extra[0],validate=True),np.uint8).reshape(36,36,3)
                obs=obs+(crop,)
            yield at,size,obs

def serialize(a):
    array=np.asarray(a)
    return np.where(np.isfinite(array),array,None).tolist()

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video",type=Path)
    cli.add_argument("--output",type=Path,help="Optional .jsonl.gz output; otherwise writes JSONL to stdout")
    cli.add_argument("--ffmpeg")
    cli.add_argument("--with-crops",action="store_true",help="Include spatial RGB crops for the optional temporal CNN")
    args=cli.parse_args()
    f=gzip.open(args.output,"wt") if args.output else sys.stdout
    try:
        for at,size,obs in samples(args.video,args.ffmpeg,args.with_crops):
            rgb,bbox,valid,oval,obox,oval_ok=obs[:6]
            row=[at,size,serialize(rgb),serialize(bbox),valid,serialize(oval),serialize(obox),oval_ok]
            if args.with_crops:row.append(base64.b64encode(obs[6].tobytes()).decode("ascii"))
            f.write(json.dumps(row,allow_nan=False)+"\n")
    finally:
        if args.output:f.close()

