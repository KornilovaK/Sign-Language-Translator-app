"""Local, manually segmented camera experiment with two frozen Slovo classifiers.

No recordings or landmarks are saved. This is not a continuous sign translator.
"""
from pathlib import Path
from collections import deque
import threading,time
import cv2,mediapipe as mp,numpy as np,torch
from torch import nn
import torch.nn.functional as F
from fastapi import HTTPException

ROOT=Path(__file__).resolve().parents[1]
HAND=ROOT/'models/hand_landmarker.task';POSE=ROOT/'models/pose_landmarker_lite.task'
CHECKPOINTS=[('World','body-exp-world_full-37.pt','world_full'),('World + тело','body-exp-world_body_cnn_tuned-37.pt','world_body_cnn_tuned')]
MAX_FRAMES=240;MIN_FRAMES=20;MIN_AUTO_FRAMES=10

class Net(nn.Module):
    def __init__(self,n,classes):
        super().__init__();self.c1=nn.Conv1d(n,64,3);self.c2=nn.Conv1d(64,64,3);self.drop=nn.Dropout(0.0)
        self.head=nn.Sequential(nn.Linear(512,100),nn.ReLU(),nn.Linear(100,classes))
    def forward(self,x):
        x=F.relu(self.c1(x.transpose(1,2)));x=F.relu(self.c2(x));x=self.drop(x)
        return self.head(F.adaptive_avg_pool1d(x,8).flatten(1))

class Predictor:
    def __init__(self,path,expected):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['config'][0]!=expected or ck['config'][2:5]!=('full','zero','cnn'):raise ValueError('Unexpected checkpoint configuration')
        self.kind=ck['config'][1];self.labels=ck['labels'];self.mean=ck['world_mean'].numpy();self.std=ck['world_std'].numpy()
        self.body_mean=ck['body_mean'].numpy();self.body_std=ck['body_std'].numpy()
        n=130 if self.kind=='world' else 217
        self.net=Net(n,len(self.labels));self.net.load_state_dict(ck['state_dict']);self.net.eval()
    def features(self,world,image,mask,shoulders,visibility,aspect):
        # Must match compare_body_missing.py: observed values, no interpolation.
        valid=mask.astype(bool);w=(((world-self.mean)/self.std)*valid[:,:,None,None]).reshape(len(world),126)
        fill=np.zeros_like(valid,dtype=np.float32);parts=[w]
        if self.kind=='world_body':
            p=shoulders[:,:,:2].copy();p[:,:,0]*=aspect
            center=p.mean(1);scale=np.linalg.norm(p[:,0]-p[:,1],axis=1)
            pose=np.all(visibility>=.5,axis=1)&(scale>=.05)&np.isfinite(scale)
            pos=image[:,:,:,:2].copy();pos[:,:,:,0]*=aspect
            body=np.zeros_like(pos);body_valid=valid&pose[:,None]
            for h in range(2):
                k=body_valid[:,h];body[k,h]=(pos[k,h]-center[k,None,:])/scale[k,None,None]
            body=(((body-self.body_mean)/self.body_std)*body_valid[:,:,None,None]).reshape(len(world),84)
            parts.append(body)
        parts.extend([valid.astype(np.float32),fill])
        if self.kind=='world_body':parts.extend([body_valid.astype(np.float32),pose[:,None].astype(np.float32)])
        return np.concatenate(parts,axis=1).astype(np.float32)
    def predict(self,world,image,mask,shoulders,visibility,aspect):
        x=self.features(world,image,mask,shoulders,visibility,aspect)
        with torch.no_grad():scores=self.net(torch.from_numpy(x[None]))[0].numpy()
        indices=np.argsort(scores)[::-1][:3]
        return {'label':self.labels[int(indices[0])], 'alternatives':[self.labels[int(j)] for j in indices]}

class LiveSession:
    def __init__(self, include_body=True):
        self.include_body=include_body
        checkpoints=CHECKPOINTS if include_body else CHECKPOINTS[:1]
        required=[HAND,*([POSE] if include_body else []),*[ROOT/'models'/name for _,name,_ in checkpoints]]
        for p in required:
            if not p.is_file():raise RuntimeError(f'Отсутствует {p.name}; см. инструкцию в web/README.md')
        torch.set_num_threads(2)
        self.predictors=[(name,Predictor(ROOT/'models'/filename,expected)) for name,filename,expected in checkpoints]
        self.hand=mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2))
        self.pose=None
        if include_body:
            try:
                self.pose=mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(POSE)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1))
            except Exception:self.hand.close();raise
        self.lock=threading.Lock();self.timestamp=0;self.last_used=time.monotonic();self.collecting=False;self.frames=[]
        self.recent=deque();self.since_prediction=0
    def close(self):
        self.hand.close()
        if self.pose:self.pose.close()
        self.frames.clear();self.recent.clear()
    def begin(self):
        with self.lock:
            self.last_used=time.monotonic();self.frames.clear();self.collecting=True
        return {'ok':True,'max_frames':MAX_FRAMES}
    def finish(self):
        with self.lock:
            self.last_used=time.monotonic();self.collecting=False
            records=self.frames;self.frames=[]
            if len(records)<MIN_FRAMES:raise HTTPException(400,f'Получено {len(records)} кадров: нужно хотя бы {MIN_FRAMES}. Попробуйте дольше удерживать запись.')
            world=np.stack([r[0] for r in records]);image=np.stack([r[1] for r in records]);mask=np.stack([r[2] for r in records]);shoulders=np.stack([r[3] for r in records]);visibility=np.stack([r[4] for r in records]);aspects=np.array([r[5] for r in records])
            if not mask.any():raise HTTPException(400,'Руки не обнаружены в записанном фрагменте. Попробуйте снова.')
            if np.ptp(aspects)>0.005:raise HTTPException(400,'Формат кадра изменился во время записи. Попробуйте снова.')
            results=[{'model':name,**model.predict(world,image,mask,shoulders,visibility,float(aspects[0]))} for name,model in self.predictors]
            pose_fraction=float(np.mean(np.all(visibility>=.5,axis=1)))
            return {'frames':len(records),'with_hands':int(mask.any(axis=1).sum()),'shoulder_visible_fraction':pose_fraction if self.include_body else None,'results':results}
    def process(self,encoded,auto=False):
        with self.lock:
            self.last_used=time.monotonic();image=cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)
            if image is None:raise HTTPException(400,'Не удалось прочитать кадр')
            h,w=image.shape[:2];rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);self.timestamp=max(self.timestamp+1,int(time.monotonic()*1000))
            mpimage=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            hands=self.hand.detect_for_video(mpimage,self.timestamp);pose=self.pose.detect_for_video(mpimage,self.timestamp) if self.pose else None
            world=np.zeros((2,21,3),np.float32);im=np.zeros_like(world);present=np.zeros(2,bool);detected=[]
            for side,wl,il in zip(hands.handedness,hands.hand_world_landmarks,hands.hand_landmarks):
                label=side[0].category_name
                if label not in ('Left','Right'):continue
                i=0 if label=='Left' else 1
                if present[i]:continue
                world[i]=[[p.x,p.y,p.z] for p in wl];im[i]=[[p.x,p.y,p.z] for p in il];present[i]=True
                detected.append({'side':label,'points':[[p.x,p.y] for p in il]})
            shoulders=np.zeros((2,3),np.float32);visibility=np.zeros(2,np.float32)
            if pose and pose.pose_landmarks:
                for j,i in enumerate((11,12)):
                    p=pose.pose_landmarks[0][i];shoulders[j]=[p.x,p.y,p.z];visibility[j]=p.visibility or 0.
            record=(world,im,present,shoulders,visibility,w/h)
            if self.collecting and len(self.frames)<MAX_FRAMES:self.frames.append(record)
            self.recent.append((self.timestamp,record))
            while self.recent and self.timestamp-self.recent[0][0]>2000:self.recent.popleft()
            self.since_prediction+=1
            comparison=None
            if auto and not self.collecting and present.any() and len(self.recent)>=MIN_AUTO_FRAMES and self.since_prediction>=5:
                clips=[r for _,r in self.recent]
                # Slow CPUs can deliver fewer than 20 frames within two seconds.
                # Repeat positions without dropping originals; this approximation is
                # experimental and is not equivalent to the original frame rate.
                if len(clips)<MIN_FRAMES:
                    clips=[clips[i] for i in np.rint(np.linspace(0,len(clips)-1,MIN_FRAMES)).astype(int)]
                aw=np.stack([r[0] for r in clips]);ai=np.stack([r[1] for r in clips]);am=np.stack([r[2] for r in clips]);ash=np.stack([r[3] for r in clips]);av=np.stack([r[4] for r in clips]);aspects=np.array([r[5] for r in clips])
                if np.ptp(aspects)<=0.005:
                    comparison=[{'model':name,**model.predict(aw,ai,am,ash,av,float(aspects[0]))} for name,model in self.predictors]
                self.since_prediction=0
            return {'hands':len(detected),'landmarks':detected,'prediction':None,'progress':len(self.frames),'window':MAX_FRAMES,
                    'recording':self.collecting,'full':self.collecting and len(self.frames)>=MAX_FRAMES,
                    'shoulders_visible':bool((visibility>=.5).all()),'comparison':comparison,'recent_frames':len(self.recent),
                    'auto_min_frames':MIN_AUTO_FRAMES}
