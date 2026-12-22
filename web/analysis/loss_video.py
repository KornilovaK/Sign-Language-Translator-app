"""Replay whole train clips. No changes to video files or original paired landmarks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import tempfile
import cv2
import numpy as np
from preprocessing import extract_pairs as ep

DEST = ep.OUT/'loss-v1'
MODES = ('blur','resolution','dark')


def sample():
    rows = json.loads((ep.OUT/'manifest.json').read_bytes())['rows'][:3000]
    assert all(r['split']=='train' for r in rows)
    rows = [r for r in rows if r['label']!='no_event']
    np.random.default_rng(581).shuffle(rows)
    return rows[:300]


def damage(frame,mode):
    if mode=='clean':
        return frame
    if mode=='blur':
        return cv2.blur(frame,(13,1))
    if mode=='resolution':
        h,w = frame.shape[:2]
        small = cv2.resize(frame,(w//3,h//3),interpolation=cv2.INTER_AREA)
        return cv2.resize(small,(w,h),interpolation=cv2.INTER_LINEAR)
    if mode=='dark':
        return cv2.convertScaleAbs(frame,alpha=.28)
    raise ValueError(mode)


def replay(job,dest=DEST,transform=None):
    uid,mode = job
    out = dest/f'{uid}-{mode}.npz'
    if out.exists():
        return
    with np.load(ep.OUT/'clips'/f'{uid}.npz') as z:
        times = z['timestamp_ms']
    points = np.zeros((len(times),2,2),np.float32)
    seen = np.zeros(points.shape[:2],bool)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'v.mp4'
        path.write_bytes(ep.archive.read(ep.paths[uid]))
        cap = cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]) if hasattr(cv2,'CAP_PROP_N_THREADS') else cv2.VideoCapture(str(path))
        with ep.mp.tasks.vision.HandLandmarker.create_from_options(ep.options) as detector:
            for i,t in enumerate(times):
                ok,frame = cap.read()
                if not ok:
                    raise ValueError(uid)
                k = min(1.,640/max(frame.shape[:2]))
                frame = cv2.resize(frame,None,fx=k,fy=k,interpolation=cv2.INTER_LINEAR)
                changed = damage(frame,mode) if transform is None else transform(frame,mode,i)
                rgb = cv2.cvtColor(changed,cv2.COLOR_BGR2RGB)
                im = ep.mp.Image(image_format=ep.mp.ImageFormat.SRGB,data=rgb)
                for j,hand in enumerate(detector.detect_for_video(im,int(t)).hand_landmarks):
                    points[i,j] = hand[0].x,hand[0].y
                    seen[i,j] = True
        cap.release()
    temp = out.with_suffix('.tmp.npz')
    np.savez_compressed(temp,wrist=points,seen=seen)
    temp.replace(out)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    jobs = [(r['video_id'],MODES[i%3]) for i,r in enumerate(sample())]
    jobs += [(u,'clean') for u,_ in jobs[:30]]
    with ProcessPoolExecutor(3,initializer=ep.init) as pool:
        for i,_ in enumerate(pool.map(replay,jobs),1):
            if i%30==0:
                print(i,flush=True)
