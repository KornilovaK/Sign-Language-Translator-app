"""Check for a second hand on eight clips with strong two-hand deficits."""
import json,zipfile
from pathlib import Path
import cv2
import numpy as np
from analysis.hard160 import CACHE,D,decode,MODEL,offset,flags,val

def main():
    import mediapipe as mp
    cv2.setNumThreads(1)
    pool=json.loads((CACHE/'peers.json').read_bytes())
    archive=zipfile.ZipFile(D.parent.parent/'slovo-hd/slovo.zip')
    paths={Path(n).stem:n for n in archive.namelist() if n.endswith('.mp4')}
    v=mp.tasks.vision
    opt=v.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),num_hands=2)
    x=np.load(D/'val_fused.npy',mmap_mode='r')
    stats=np.load(D/'stats.npz')
    results=[]
    with v.HandLandmarker.create_from_options(opt) as detector:
        for r in pool:
            if r['sample'][0]>=.1 or r['median'][1]-r['sample'][1]<=.5:continue
            key=r['id']
            i=next(i for i,u in enumerate(val) if u['video_id']==key)
            sl=slice(*offset[i:i+2])
            z=np.load(CACHE/(key+'.pose.npz'))
            pose=z['pose']
            present=flags[sl,:2]>0
            old=(x[sl,:126]*stats['std'][:126]+stats['mean'][:126]).reshape(-1,2,21,3)
            take=set(np.flatnonzero((present.sum(1)==1)&z['valid'].astype(bool)))
            hits=[]
            for t,im in decode(archive,paths,key,take):
                h,w=im.shape[:2]
                side=int(present[t,0])
                wrist=pose[t,15+side,:2]*[w,h]
                span=np.linalg.norm((pose[t,11,:2]-pose[t,12,:2])*[w,h])
                if span<.05*h:continue
                a,b=np.maximum(0,np.floor(wrist-.66*span)).astype(int)
                c,d=np.minimum([w,h],np.ceil(wrist+.66*span)).astype(int)
                if min(c-a,d-b)<30:continue
                pred=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im[b:d,a:c],cv2.COLOR_BGR2RGB)))
                for u in pred.hand_landmarks:
                    pt=np.array([u[0].x*(c-a)+a,u[0].y*(d-b)+b])
                    if (np.linalg.norm(pt-wrist)<.22*span and
                        np.linalg.norm(pt-old[t,1-side,0,:2]*h)>.18*span and
                        np.linalg.norm(pt-pose[t,16-side,:2]*[w,h])>np.linalg.norm(pt-wrist)+.04*span):
                        hits.append(t)
                        break
            result=dict(id=key,label=r['label'],attempted=len(take),hits=hits)
            results.append(result)
            print(result,flush=True)
    (CACHE/'second.json').write_text(json.dumps(results,ensure_ascii=False))
if __name__=='__main__':main()
