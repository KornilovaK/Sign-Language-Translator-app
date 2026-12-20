"""CPU profile on existing local videos; no camera or disk writes.

Times decode, hand detector, pose detector and both classifier heads separately.
Results do not include browser/network or guarantee real-time recognition quality.
"""
from pathlib import Path
from collections import deque
import time,json
import cv2,mediapipe as mp,numpy as np,torch
from demo.live_slovo import Predictor,ROOT,CHECKPOINTS,HAND,POSE

def main():
    torch.set_num_threads(2)
    paths=sorted((ROOT/'data/slovo-video-pilot').glob('train-*.mp4'))
    hand=mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2))
    pose=mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(POSE)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1))
    predictors=[Predictor(ROOT/'models'/p,c) for _,p,c in CHECKPOINTS]; time_parts={x:[] for x in ['decode_prepare','hand','pose','prediction_both']}; buf=deque(maxlen=40);n=0;ts=0
    try:
        for path in paths:
            cap=cv2.VideoCapture(str(path))
            try:
                while True:
                    t=time.perf_counter();ok,frame=cap.read()
                    if not ok:break
                    frame=cv2.flip(frame,1);h,w=frame.shape[:2];frame=cv2.resize(frame,(480,round(480*h/w)));mpimage=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));time_parts['decode_prepare'].append(time.perf_counter()-t)
                    ts+=34;t=time.perf_counter();hr=hand.detect_for_video(mpimage,ts);time_parts['hand'].append(time.perf_counter()-t)
                    t=time.perf_counter();pr=pose.detect_for_video(mpimage,ts);time_parts['pose'].append(time.perf_counter()-t)
                    world=np.zeros((2,21,3),np.float32);im=np.zeros_like(world);mask=np.zeros(2,bool)
                    for side,wl,il in zip(hr.handedness,hr.hand_world_landmarks,hr.hand_landmarks):
                        if side[0].category_name not in ('Left','Right'):continue
                        k=0 if side[0].category_name=='Left' else 1
                        world[k]=[[p.x,p.y,p.z] for p in wl];im[k]=[[p.x,p.y,p.z] for p in il];mask[k]=True
                    shoulder=np.zeros((2,3),np.float32);vis=np.zeros(2,np.float32)
                    if pr.pose_landmarks:
                        for j,k in enumerate((11,12)):
                            p=pr.pose_landmarks[0][k];shoulder[j]=[p.x,p.y,p.z];vis[j]=p.visibility or 0.
                    buf.append((world,im,mask,shoulder,vis,w/h));n+=1
                    if len(buf)>=20 and n%5==0:
                        t=time.perf_counter();vs=[np.stack([r[k] for r in buf]) for k in range(5)]
                        for pred in predictors:pred.predict(*vs,w/h)
                        time_parts['prediction_both'].append(time.perf_counter()-t)
            finally:cap.release()
    finally:hand.close();pose.close()
    totals={k:{'n':len(v),'mean_ms':round(float(np.mean(v))*1000,2),'median_ms':round(float(np.median(v))*1000,2),'p95_ms':round(float(np.quantile(v,.95))*1000,2)} for k,v in time_parts.items()}
    print(json.dumps({'frames':n,'files':[p.name for p in paths],'stages':totals,'note':'sequential CPU only; detector states continue across clips; no browser or JPEG encoding'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
