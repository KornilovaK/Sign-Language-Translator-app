"""Fresh MediaPipe Video vs cropped Image detector. Outputs raw detections only."""
from concurrent.futures import ProcessPoolExecutor
import json,tempfile,zipfile
import cv2,numpy as np
from analysis.contact_audit import OUT, DATA
from preprocessing.slovo_data import ROOT


def init():
    global mp,V,archive,paths,coords,crop_detector
    import mediapipe as mp
    V=mp.tasks.vision
    cv2.setNumThreads(1)
    archive=zipfile.ZipFile(DATA.parent/'slovo-hd/slovo.zip')
    paths={s.split('/')[-1][:-4]:s for s in archive.namelist() if s.endswith('.mp4')}
    coords={}
    selected=json.loads((OUT/'selection.json').read_bytes())
    for f in (DATA/'features').glob('*/*.npz'):
        with np.load(f) as z:
            ids=z['video_id'].tolist()
            if not set(selected).intersection(ids): continue
            p,m,off,h0,h1=[z[k] for k in ('pose','masks','offsets','h0','h1')]
            for i,u in enumerate(ids):
                if u in selected:
                    sl=slice(*off[i:i+2])
                    coords[u]=(p[sl].copy(),m[sl].copy(),np.stack([h0[sl],h1[sl]],1))
    crop_detector=detector(False)


def detector(video):
    mode=V.RunningMode.VIDEO if video else V.RunningMode.IMAGE
    return V.HandLandmarker.create_from_options(V.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/hand_landmarker.task')),
        num_hands=2,running_mode=mode,min_hand_detection_confidence=.5 if video else .3,
        min_hand_presence_confidence=.5 if video else .3))


def detect(model,img,t=None):
    im=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    pred=model.detect(im) if t is None else model.detect_for_video(im,t)
    pts=np.full((2,21,3),np.nan,np.float32)
    for i,hand in enumerate(pred.hand_landmarks):
        pts[i]=[(j.x,j.y,j.z) for j in hand]
    return pts


def extract(u):
    p,m,old=coords[u]
    dst=OUT/(u+'.npz')
    if dst.exists():return u
    target=json.loads((OUT/'selection.json').read_bytes())[u][1]
    full=[]; crops=[]
    with tempfile.NamedTemporaryFile(suffix='.mp4') as file, detector(True) as model:
        file.write(archive.read(paths[u]));file.flush()
        cap=cv2.VideoCapture(file.name)
        fps=cap.get(5)
        while True:
            ok,frame=cap.read()
            if not ok:break
            i=len(full);h,w=frame.shape[:2]
            scale=min(1,720/w,1280/h)
            full.append(detect(model,cv2.resize(frame,None,fx=scale,fy=scale),round(i*1000/fps)))
            xy=p[i,:,:2]*[w,h]
            center=xy[15:17].mean(0)
            rad=int(max(.75*np.linalg.norm(xy[11]-xy[12]),.16*w))
            x,y=np.maximum(0,(center-rad).astype(int))
            a,b=np.minimum([w,h],(center+rad).astype(int))
            pts=np.full((2,21,3),np.nan,np.float32)
            if m[i,2] and min(a-x,b-y)>40:
                patch=frame[y:b,x:a]
                if i==target:cv2.imwrite(str(OUT/(u+'.jpg')),cv2.resize(patch,(180,180)))
                pts=detect(crop_detector,patch)
                pts=(pts*[a-x,b-y,a-x]+[x,y,0])/[w,h,w]
            crops.append(pts)
        cap.release()
    assert len(full)==len(m),(u,len(full),len(m))
    np.savez_compressed(dst,old=old,m=m,p=p,aspect=w/h,full=full,crop=crops)
    return u


if __name__=='__main__':
    with ProcessPoolExecutor(3,initializer=init) as pool:
        for i,u in enumerate(pool.map(extract,json.loads((OUT/'selection.json').read_bytes()))):
            print(i+1,u,flush=True)
