"""Secondary detector check on matched single-frame gaps. Never interpret as ground truth."""
import json,tempfile,zipfile,csv
import cv2
import numpy as np
from analysis.natural_gaps import RESULT,DATA
from analysis.contact_expanded import ROOT


def run():
    import mediapipe as mp
    rows=json.loads((RESULT/'bounded.json').read_bytes())
    pool=[r for r in rows if r['length']==1 and r.get('mode',2)<2]
    rng=np.random.default_rng(42)
    rng.shuffle(pool)
    sample=[]; seen=set()
    for lower,upper in [(-1,.05),(.05,1)]:
        n=0
        for r in pool:
            if lower<r['risk']<=upper and r['uid'] not in seen:
                seen.add(r['uid']);sample.append(r);n+=1
                if n==120:break
    lookup={}
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids=z['video_id'].tolist()
            if not seen.intersection(ids):continue
            offsets,p=z['offsets'],z['pose']
            for i,u in enumerate(ids):
                if u in seen:lookup[u]=p[offsets[i]:offsets[i+1]].copy()
    v=mp.tasks.vision
    opts=v.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/hand_landmarker.task')),
        num_hands=2,min_hand_detection_confidence=.3,min_hand_presence_confidence=.3)
    cv2.setNumThreads(1)
    results=[]
    with zipfile.ZipFile(DATA.parent/'slovo-hd/slovo.zip') as archive,v.HandLandmarker.create_from_options(opts) as detector:
        paths={p.split('/')[-1][:-4]:p for p in archive.namelist() if p.endswith('.mp4')}
        for r in sample:
            uid,t,mode=r['uid'],r['start'],r['mode']
            with tempfile.NamedTemporaryFile(suffix='.mp4') as f:
                f.write(archive.read(paths[uid]));f.flush()
                cap=cv2.VideoCapture(f.name)
                assert int(cap.get(7))==len(lookup[uid])
                for _ in range(t+1):assert cap.grab()
                ok,frame=cap.retrieve();cap.release()
                assert ok
            h,w=frame.shape[:2]
            p=lookup[uid][t,:,:2]*[w,h]
            scale=np.linalg.norm(p[11]-p[12])
            wrist=p[15+mode]
            center=(wrist+p[19+mode])/2
            radius=.52*scale
            x,y=np.maximum(0,(center-radius).astype(int))
            right,bottom=np.minimum([w,h],(center+radius).astype(int))
            crop=frame[y:bottom,x:right]
            row=dict(uid=uid,risk=r['risk'],error=None)
            results.append(row)
            if min(crop.shape[:2])<32:continue
            res=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)))
            choices=[]
            for landmarks in res.hand_landmarks:
                a=np.array([(q.x,q.y) for q in landmarks])*[right-x,bottom-y]+[x,y]
                d=np.linalg.norm(a[0]-wrist)
                if d<.25*scale and d+.04*scale<np.linalg.norm(a[0]-p[16-mode]):
                    choices.append((d,a))
            if choices:
                a=min(choices,key=lambda q:q[0])[1]
                row['error']=float(np.linalg.norm(a-np.array(r['middle'][mode])*h,axis=1).mean()/scale)
            if len(results)%25==0:print(len(results),flush=True)
    (RESULT/'rgb.json').write_text(json.dumps(results))
    for accept in [True,False]:
        sub=[r for r in results if (r['risk']<=.05)==accept]
        e=np.array([r['error'] for r in sub if r['error'] is not None])
        print(accept,len(sub),len(e),np.median(e),sum(e<.05),flush=True)


if __name__=='__main__':
    run()
