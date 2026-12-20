"""Offline smoke test: video frames through local live-session segmentation."""
from pathlib import Path
import time
import cv2
import numpy as np
from fastapi import HTTPException
from demo.live_slovo import LiveSession

root=Path(__file__).resolve().parents[1]
clip=root/'data/slovo-video-pilot/train-school.mp4'
cap=cv2.VideoCapture(str(clip));session=LiveSession();frames=0;t=time.monotonic();session.begin()
try:
    while frames<30:
        ok,im=cap.read()
        if not ok:break
        im=cv2.flip(im,1);h,w=im.shape[:2];im=cv2.resize(im,(480,round(480*h/w)));ok,jpeg=cv2.imencode('.jpg',im)
        r=session.process(jpeg.tobytes(),auto=True);frames+=1
    r=session.finish();assert r['frames']==frames and r['with_hands']>0 and len(r['results'])==2
    print('manual pipeline:',r['frames'],'frames, hands',r['with_hands'],'results',[(x['model'],x['label']) for x in r['results']],'fps',round(frames/(time.monotonic()-t),1))
    cap.set(cv2.CAP_PROP_POS_FRAMES,0); has_auto=False
    for _ in range(30):
        ok,im=cap.read()
        if not ok:break
        im=cv2.flip(im,1);h,w=im.shape[:2];im=cv2.resize(im,(480,round(480*h/w)));_,j=cv2.imencode('.jpg',im)
        has_auto |= session.process(j.tobytes(),auto=True)['comparison'] is not None
    assert has_auto, 'No automatic prediction was produced'
    print('pass: sliding-window mode produced both predictions')
    session.begin();blank=np.zeros((360,480,3),np.uint8);_,jpeg=cv2.imencode('.jpg',blank)
    for _ in range(20):session.process(jpeg.tobytes())
    try:session.finish();raise AssertionError('must reject no-hand fragment')
    except HTTPException as e:assert e.status_code==400
    print('pass: blank no-hand recording is rejected; no data saved')
finally:cap.release();session.close()
