"""Smoke-test fast mode and consistency of world-only classifier."""
from pathlib import Path
import cv2
from demo.live_slovo import LiveSession,Predictor,ROOT

path=Path(__file__).resolve().parents[1]/'data/slovo-video-pilot/train-school.mp4'
fast=LiveSession(include_body=False);cap=cv2.VideoCapture(str(path));fast.begin();count=0
try:
    assert fast.pose is None and len(fast.predictors)==1
    while count<25:
        ok,frame=cap.read()
        if not ok:break
        frame=cv2.flip(frame,1);h,w=frame.shape[:2];frame=cv2.resize(frame,(480,round(480*h/w)));_,jpg=cv2.imencode('.jpg',frame)
        out=fast.process(jpg.tobytes(),auto=False);count+=1
    result=fast.finish();assert result['frames']==25 and len(result['results'])==1 and result['shoulder_visible_fraction'] is None
    print('pass: fast mode processes 25 frames without pose and returns world prediction',result['results'][0]['label'])
finally:cap.release();fast.close()
