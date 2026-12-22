"""Unmirrored VIDEO detections, paired by detector index, never by handedness."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from pathlib import Path
import argparse,hashlib,json,os,tempfile,time,zipfile
import cv2
import numpy as np
from preprocessing.slovo_data import DATA, ROOT

OUT=DATA/'paired-v1'
MODEL=ROOT/'models/hand_landmarker.task'
SEED=20261221


def manifest():
    rows=[]
    for part in ('train','val','test'):
        rows.extend(dict(r,split=part) for r in json.loads((DATA/f'balanced-v2/prepared/{part}.json').read_bytes()))
    assert len(rows)==len({r['video_id'] for r in rows})==20400
    rng=np.random.default_rng(SEED)
    groups=defaultdict(list)
    for r in rows:
        if r['split']=='train':groups[r['target']].append(r)
    freq=Counter()
    pilot=[]
    for _ in range(3):
        for key in rng.permutation(sorted(groups)):
            pool=groups[key]
            if not pool:continue
            rng.shuffle(pool)
            chosen=min(pool,key=lambda r:freq[r['signer']])
            pool.remove(chosen)
            pilot.append(chosen)
            freq[chosen['signer']]+=1
    extra=[r for pool in groups.values() for r in pool]
    rng.shuffle(extra)
    pilot.extend(extra[:3000-len(pilot)])
    rng.shuffle(pilot)
    seen={r['video_id'] for r in pilot}
    return pilot+[r for r in rows if r['video_id'] not in seen]


def init():
    global mp,archive,paths,options
    import mediapipe as mp
    cv2.setNumThreads(1)
    archive=zipfile.ZipFile(DATA.parent/'slovo-hd/slovo.zip')
    paths={Path(p).stem:p for p in archive.namelist() if p.endswith('.mp4')}
    v=mp.tasks.vision
    options=v.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=v.RunningMode.VIDEO,num_hands=2)


def extract(row):
    u=row['video_id']
    dst=OUT/'clips'/f'{u}.npz'
    try:
        if dst.exists():
            with np.load(dst) as z:
                if (z['image_xyz'].shape==z['world_xyz'].shape==(row['frames'],2,21,3)
                    and z['present'].shape==(row['frames'],2) and z['uid'].item()==u):
                    return 'cached',0
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'clip.mp4'
            path.write_bytes(archive.read(paths[u]))
            cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]) if hasattr(cv2,'CAP_PROP_N_THREADS') else cv2.VideoCapture(str(path))
            fps=cap.get(5); n=row['frames']
            if not cap.isOpened() or fps<=0:raise ValueError('decoder')
            coords=np.zeros((2,n,2,21,3),dtype='f')
            present=np.zeros((n,2),bool)
            side=np.full((n,2),-1,np.int8)
            conf=np.zeros((n,2),dtype='f')
            stamps=np.rint(np.arange(n)*1000/fps).astype('int64')
            with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
                for t in range(n):
                    ok,frame=cap.read()
                    if not ok:raise ValueError(f'truncated at {t}/{n}')
                    h,w=frame.shape[:2]
                    scale=min(1.,640/max(h,w))
                    small=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
                    im=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB))
                    result=detector.detect_for_video(im,int(stamps[t]))
                    for j,(img,world,hand) in enumerate(zip(result.hand_landmarks,result.hand_world_landmarks,result.handedness,strict=True)):
                        for k,landmarks in enumerate((img,world)):
                            coords[k,t,j]=[(q.x,q.y,q.z) for q in landmarks]
                        present[t,j]=True
                        side[t,j]=int(hand[0].category_name=='Right')
                        conf[t,j]=hand[0].score
            more=cap.grab()
            cap.release()
            if more or not np.isfinite(coords).all():raise ValueError('frame count or coordinates')
        temp=dst.with_suffix('.tmp.npz')
        np.savez_compressed(temp,uid=u,image_xyz=coords[0],world_xyz=coords[1],present=present,
            detector_right=side,handedness_score=conf,timestamp_ms=stamps,source_fps=fps,
            width=w,height=h,mirrored=False)
        temp.replace(dst)
        return 'done',n
    except Exception as exc:
        return f'{u}: {exc}',0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    (OUT/'clips').mkdir(exist_ok=True,parents=True)
    rows=manifest()
    config=dict(seed=SEED,model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),long_edge=640,
                order='detector',mirrored=False,rows=rows)
    file=OUT/'manifest.json'
    if file.exists() and json.loads(file.read_bytes())!=config:raise ValueError('changed extraction settings')
    if not file.exists():file.write_text(json.dumps(config,ensure_ascii=False))
    batch=rows if args.all else rows[:3000]
    print('clips, labels, signers, frames, full frames:',len(batch),len({r['target'] for r in batch}),
          len({r['signer'] for r in batch}),sum(r['frames'] for r in batch),sum(r['frames'] for r in rows),flush=True)
    start=time.monotonic(); counts=Counter();frames=0
    with ProcessPoolExecutor(args.workers,initializer=init) as pool:
        for i,(status,n) in enumerate(pool.map(extract,batch),1):
            counts[status]+=1;frames+=n
            if status not in ('done','cached'):print(status,flush=True)
            if i in (10,30) or i%100==0 or i==len(batch):
                print(i,counts['done'],counts['cached'],frames,round(time.monotonic()-start,2),flush=True)
    if counts['done']+counts['cached']!=len(batch):raise SystemExit('Incomplete extraction')


if __name__=='__main__':
    main()
