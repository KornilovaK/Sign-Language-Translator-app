"""Paired ablations on train v2. Each clip contributes a single target."""
import os,json,zipfile,tempfile
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from analysis.contact_audit import OUT,DATA,masks,stretches
from preprocessing.slovo_data import ROOT
D=OUT/'expanded'


def select():
    meta={r['video_id']:r for r in json.loads((DATA/'balanced-v2/train.json').read_bytes())}
    skip=set(json.loads((OUT/'selection.json').read_bytes()))
    pool={'loss':[],'masked':[],'single':[]}
    for f in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(f) as z:
            ids,off,p,m,w,h=[z[k] for k in ('video_id','offsets','pose','masks','width','height')]
            candidates=[]
            for i,u in enumerate(ids.tolist()):
                if u in skip or u not in meta or meta[u]['source_gloss']=='no_event':continue
                sl=slice(*off[i:i+2])
                pose=p[sl];mask=m[sl].astype(bool);a=w[i]/h[i]
                valid,d,c,_=masks(pose,mask,a)
                xy=pose[:,:,:2]*[a,1.]
                width=np.linalg.norm(xy[:,11]-xy[:,12],axis=1).clip(.05)
                dist=np.linalg.norm(xy[:,15:23:2,None]-xy[:,None,16:23:2],axis=-1).min((1,2))/width
                for key,cond in [('loss',valid&(dist<.12)&(c<2)),('masked',valid&(dist<.12)&(c==2)),
                                 ('single',valid&(dist>.6)&(c==1)&(c.max()==1))]:
                    runs=[(l,r) for l,r in stretches(cond) if r-l>=3 and l>0 and r<len(c)]
                    if not runs:continue
                    l,r=max(runs,key=lambda b:b[1]-b[0])
                    t=int((l+r-1)//2)
                    candidates.append((key,u,t,sl))
                    break
            if not candidates:continue
            h0,h1=z['h0'],z['h1']
            for key,u,t,sl in candidates:
                pool[key].append((u,key,t,p[sl].copy(),m[sl].copy(),np.stack([h0[sl],h1[sl]],1)))
    rng=np.random.default_rng(334)
    items={}
    for key,n in [('loss',300),('masked',80),('single',60)]:
        print(key,len(pool[key]),flush=True)
        for i in rng.choice(len(pool[key]),n,replace=False):
            u,group,t,p,m,old=pool[key][i]
            np.savez(D/(u+'.input.npz'),p=p,m=m,old=old)
            items[u]=[group,t,meta[u]['source_gloss'],meta[u]['signer_id']]
    (D/'selection.json').write_text(json.dumps(items,ensure_ascii=False))


def detector(conf=.3,video=False,lite=False):
    v=mp.tasks.vision
    path=D/'lite.task' if lite else ROOT/'models/hand_landmarker.task'
    return v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),num_hands=2,
        running_mode=v.RunningMode.VIDEO if video else v.RunningMode.IMAGE,
        min_hand_detection_confidence=conf,min_hand_presence_confidence=conf))


def init():
    global mp,detectors,archive,paths
    import mediapipe as mp
    cv2.setNumThreads(1)
    detectors={k:detector(k) for k in (.2,.3,.5)}
    detectors['lite']=detector(lite=True)
    archive=zipfile.ZipFile(DATA.parent/'slovo-hd/slovo.zip')
    paths={s.split('/')[-1][:-4]:s for s in archive.namelist() if s.endswith('.mp4')}


def region(frame,p,radius,side=None):
    h,w=frame.shape[:2];q=p[:,:2]*[w,h]
    mid=q[15:17].mean(0) if side is None else q[15+side]*.45+q[19+side]*.55
    r=max(.15*w,radius*np.linalg.norm(q[11]-q[12]))
    x,y=np.maximum(0,(mid-r).astype(int));a,b=np.minimum([w,h],(mid+r).astype(int))
    if min(a-x,b-y)<48:return (frame,0,0)
    return frame[y:b,x:a],x,y


def infer(model,box,t=None):
    img,x,y=box
    im=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    res=model.detect(im) if t is None else model.detect_for_video(im,t)
    pts=np.full((2,21,2),np.nan)
    for j,hand in enumerate(res.hand_landmarks):
        pts[j]=np.array([(a.x,a.y) for a in hand])*[img.shape[1],img.shape[0]]+[x,y]
    return pts


def process(item):
    u,(key,t,*_)=item
    dst=D/(u+'.out.npz')
    if dst.exists():return
    with np.load(D/(u+'.input.npz')) as inp:p=inp['p']
    with tempfile.NamedTemporaryFile(suffix='.mp4') as f:
        f.write(archive.read(paths[u]));f.flush()
        cap=cv2.VideoCapture(f.name);fps=cap.get(5)
        assert int(cap.get(7))==len(p),u
        frames={}
        for j in range(min(t+5,len(p))):
            assert cap.grab()
            if j>=t-4:frames[j]=cap.retrieve()[1]
        cap.release()
    frame=frames[t];h,w=frame.shape[:2]
    box=region(frame,p[t],.75)
    out={'base':infer(detectors[.3],box),'tight':infer(detectors[.3],region(frame,p[t],.5)),
         'wide':infer(detectors[.3],region(frame,p[t],1.05)),
         'low':infer(detectors[.2],box),'high':infer(detectors[.5],box),
         'lite':infer(detectors['lite'],box),'full':infer(detectors[.3],(frame,0,0))}
    for name,step in [('forward',1),('reverse',-1)]:
        with detector(video=True) as model:
            for k,j in enumerate(range(max(0,min(t-step*4,len(p)-1)),t+step,step)):
                out[name]=infer(model,region(frames[j],p[j],.75),round(k*1000/fps))
    out['split']=np.concatenate([infer(detectors[.3],region(frame,p[t],.44,j)) for j in (0,1)])
    scale=min(1,900/max(h,w))
    cv2.imwrite(str(D/(u+'.jpg')),cv2.resize(frame,None,fx=scale,fy=scale))
    np.savez(dst,size=[w,h],**{k:v/[w,h] for k,v in out.items()})


if __name__=='__main__':
    if not (D/'selection.json').exists():select()
    items=json.loads((D/'selection.json').read_bytes())
    with ProcessPoolExecutor(int(os.getenv('WORKERS','3')),initializer=init) as pool:
        for i,_ in enumerate(pool.map(process,items.items())):
            if i%20==19:print(i+1,flush=True)
