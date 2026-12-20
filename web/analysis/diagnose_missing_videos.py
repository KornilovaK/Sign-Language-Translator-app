"""Re-extract hands on available no-hand clips, keeping source orientation.

Diagnostic only: original precomputed coordinates are not overwritten.
"""
import json,time
from pathlib import Path
import cv2,mediapipe as mp,numpy as np
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data/slovo-full-study';video=D/'audit-videos';rows=json.loads((video/'manifest.json').read_text(encoding='utf8'));rows=[r for r in rows if r['prior_nohands']]
result=[]
for r in rows:
 for width in (480,720):
  cap=cv2.VideoCapture(str(video/(r['video_id']+'.mp4')));fps=cap.get(cv2.CAP_PROP_FPS);options=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/hand_landmarker.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2)
  n=found=two=0;ts=-1;start=time.monotonic()
  try:
   with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
    while True:
     ok,frame=cap.read()
     if not ok:break
     h,w=frame.shape[:2];frame=cv2.resize(frame,(width,max(1,round(width*h/w))));rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB);ts=max(round(n*1000/fps),ts+1)
     out=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),ts);n+=1;found+=bool(out.hand_landmarks);two+=len(out.hand_landmarks)>1
  finally:cap.release()
  x={'video_id':r['video_id'],'label':r['label'],'width':width,'frames':n,'with_hands':found,'with_two_hands':two,'seconds':round(time.monotonic()-start,2)};result.append(x);print(json.dumps(x,ensure_ascii=False),flush=True)
(D/'audit-missing-reextract.json').write_text(json.dumps({'warning':'diagnostic on five convenience samples; MediaPipe 1.5.0 Hands model unmirrored; no source overwrite', 'items':result},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
