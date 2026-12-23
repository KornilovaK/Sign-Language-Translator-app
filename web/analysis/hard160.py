"""Local Slovo audit. Re-detect only frames with zero D6 hands. No test access."""
import json, tempfile, zipfile
from pathlib import Path
import cv2
import numpy as np
from analysis.e_common import D, OUT
from preprocessing.extract_pairs import MODEL
from preprocessing.detection_fusion import align

CACHE=OUT/'hard160'
CACHE.mkdir(exist_ok=True)
cases=[r for r in json.loads((OUT/'followup.json').read_bytes()) if not r['top5'] and not r['recovered']]
assert len(cases)==160
val=json.loads((D/'val.json').read_bytes())
train=json.loads((D/'train.json').read_bytes())
offset=np.load(D/'val_offsets.npy')
flags=np.load(D/'val_flags.npy',mmap_mode='r')
methods=['raw','gamma','clahe','crop']

def peers():
    out={}
    for r in cases:
        pool=[v for v in train if v['label']==r['label'] and not v['signer'].startswith(r['signer'])]
        by={}
        for v in pool:
            by.setdefault(v['signer'],[]).append(v)
        assert by
        middle=np.median([v['frames'] for v in pool])
        out[r['id']]=[min(v,key=lambda a:abs(a['frames']-middle)) for v in by.values()]
    return out

def poses():
    keys={r['id'] for r in cases}
    for file in sorted((D.parent/'features').glob('*/*.npz')):
        with np.load(file) as z:
            ids=z['video_id'].tolist()
            if not keys.intersection(ids):continue
            off,p,m=z['offsets'],z['pose'],z['masks']
            for i,key in enumerate(ids):
                if key not in keys:continue
                sl=slice(*off[i:i+2])
                np.savez(CACHE/(key+'.pose.npz'),pose=p[sl],valid=m[sl,2])
                keys.remove(key)
    assert not keys

def decode(archive,paths,key,take):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'video.mp4'
        path.write_bytes(archive.read(paths[key]))
        cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if take is None: take=set(np.linspace(0,n-1,7).round().astype(int))
        for j in range(n):
            if not cap.grab():raise ValueError(key)
            if j in take:
                ok,img=cap.retrieve()
                if not ok:raise ValueError(key)
                yield j,img
        cap.release()

def run():
    import mediapipe as mp
    cv2.setNumThreads(1)
    if not all((CACHE/(r['id']+'.pose.npz')).exists() for r in cases):poses()
    v=mp.tasks.vision
    opt=v.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),num_hands=2)
    archive=zipfile.ZipFile(D.parent.parent/'slovo-hd/slovo.zip')
    paths={Path(n).stem:n for n in archive.namelist() if n.endswith('.mp4')}
    gamma=np.rint(255*(np.arange(256)/255)**.55).astype('uint8')
    clahe=cv2.createCLAHE(2.,(8,8))
    with v.HandLandmarker.create_from_options(opt) as detector:
        for i,r in enumerate(sorted(cases,key=lambda r:-r['absent'])):
            key=r['id']
            dest=CACHE/(key+'.det.npz')
            if dest.exists():continue
            j=next(k for k,row in enumerate(val) if row['video_id']==key)
            f=flags[offset[j]:offset[j+1],:2]
            take=set(np.flatnonzero(~f.any(1)))
            z=np.load(CACHE/(key+'.pose.npz'))
            pose,valid=z['pose'],z['valid'].astype(bool)
            xy=np.zeros((4,len(f),2,21,3),'f')
            world=np.zeros_like(xy)
            seen=np.zeros(xy.shape[:3],bool)
            with np.load(D.parent/'paired-v1/clips'/f'{key}.npz') as pair:
                aspect=float(pair['width']/pair['height'])
            if take:
                for t,bgr in decode(archive,paths,key,take):
                    h,w=bgr.shape[:2]
                    scale=min(1.,640/max(w,h))
                    raw=cv2.resize(bgr,None,fx=scale,fy=scale)
                    lab=cv2.cvtColor(raw,cv2.COLOR_BGR2LAB)
                    lab[:,:,0]=clahe.apply(lab[:,:,0])
                    inputs=[(raw,0,0,w,h),(cv2.LUT(raw,gamma),0,0,w,h),(cv2.cvtColor(lab,cv2.COLOR_LAB2BGR),0,0,w,h)]
                    if valid[t]:
                        wrists=pose[t,15:17,:2]*[w,h]
                        span=np.linalg.norm((pose[t,11,:2]-pose[t,12,:2])*[w,h])
                        a,b=np.maximum(0,np.floor(wrists.min(0)-.7*span)).astype(int)
                        c,d=np.minimum([w,h],np.ceil(wrists.max(0)+.7*span)).astype(int)
                        if min(c-a,d-b)>30:
                            inputs.append((bgr[b:d,a:c],a,b,c-a,d-b))
                    for k,(im,left,top,width,height) in enumerate(inputs):
                        res=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
                        for slot,(u,vv) in enumerate(zip(res.hand_landmarks,res.hand_world_landmarks)):
                            xy[k,t,slot]=[((q.x*width+left)/w,(q.y*height+top)/h,q.z*width/w) for q in u]
                            world[k,t,slot]=[(q.x,q.y,q.z) for q in vv]
                            seen[k,t,slot]=True
            np.savez_compressed(dest,xy=xy,world=world,seen=seen,aspect=aspect)
            if i%5==0:print(i,key,len(take),seen.sum(),flush=True)

if __name__=='__main__':run()
