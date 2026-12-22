"""Extra full-video replay on a separate sample. Keep original tracks as references."""
from concurrent.futures import ProcessPoolExecutor
import json
import cv2
import numpy as np
from analysis import loss_video as lv

EXTRA = ('vertical','diagonal','jpeg12','jpeg30','defocus','occlusion','motion','combined')
DEST = lv.ep.OUT/'loss-v2'


def jobs():
    rows = json.loads((lv.ep.OUT/'manifest.json').read_bytes())['rows'][:3000]
    assert all(r['split']=='train' for r in rows)
    rows = [r for r in rows if r['label']!='no_event']
    np.random.default_rng(581).shuffle(rows)
    return [(r['video_id'],EXTRA[i%len(EXTRA)]) for i,r in enumerate(rows[300:700])]


def transform(frame,mode,center,velocity):
    if mode=='vertical':
        return cv2.blur(frame,(1,13))
    if mode=='diagonal':
        return cv2.filter2D(frame,-1,np.eye(11,dtype='f')/11)
    if mode.startswith('jpeg'):
        ok,data = cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,int(mode[4:])])
        if not ok:
            raise ValueError(mode)
        return cv2.imdecode(data,cv2.IMREAD_COLOR)
    if mode=='defocus':
        return cv2.GaussianBlur(frame,(13,13),3.)
    if mode=='combined':
        return cv2.convertScaleAbs(cv2.blur(frame,(9,1)),alpha=.42)
    if mode=='motion':
        speed = np.linalg.norm(velocity)
        if speed<1:
            return frame
        d = np.rint(velocity/speed*min(9.,speed*.5)).astype(int)
        kernel = np.zeros((19,19),np.float32)
        cv2.line(kernel,tuple(9-d),tuple(9+d),1)
        return cv2.filter2D(frame,-1,kernel/kernel.sum())
    if mode=='occlusion':
        out = frame.copy()
        x,y = np.rint(center).astype(int)
        r = max(4,round(min(frame.shape[:2])*.035))
        cv2.rectangle(out,(x-r,y-r),(x+r,y+r),(100,100,100),-1)
        return out
    raise ValueError(mode)


def trajectory(points,seen):
    # Track one palm by proximity, interpolate missing observations, smooth across time.
    track = np.zeros((len(points),2))
    previous = np.array([.5,.5])
    for t in np.flatnonzero(seen.any(1)):
        palms = points[t,seen[t]][:,[0,5,9,13,17],:2].mean(1)
        previous = palms[np.linalg.norm(palms-previous,axis=1).argmin()]
        track[t] = previous
    valid = np.flatnonzero(seen.any(1))
    if not len(valid):
        return track+.5
    for k in range(2):
        track[:,k] = np.interp(np.arange(len(track)),valid,track[valid,k])
    return cv2.blur(track,(1,3),borderType=cv2.BORDER_REPLICATE)


def replay(job):
    u,mode = job
    with np.load(lv.ep.OUT/'clips'/f'{u}.npz') as z:
        centers = trajectory(z['image_xyz'],z['present'])
    speed = np.diff(centers,axis=0,prepend=centers[:1])
    def damage(frame,kind,t):
        size = np.array(frame.shape[1::-1])
        return transform(frame,kind,centers[t]*size,speed[t]*size)
    lv.replay(job,DEST,damage)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5,initializer=lv.ep.init) as pool:
        for i,_ in enumerate(pool.map(replay,jobs()),1):
            if i%25==0:
                print(i,flush=True)
