"""Compare current local session throughput on identical pre-encoded frames.

No browser, capture-device or network overhead. Repeat one short Slovo video;
not a recognition accuracy benchmark. Session/model startup is excluded.
"""
import time,json
from pathlib import Path
import cv2,numpy as np
from demo.app import Session
from demo.live_slovo import LiveSession

ROOT=Path(__file__).resolve().parents[1]
cap=cv2.VideoCapture(str(ROOT/'data/slovo-video-pilot/train-school.mp4'));frames=[]
while True:
    ok,image=cap.read()
    if not ok:break
    image=cv2.flip(image,1);h,w=image.shape[:2];image=cv2.resize(image,(480,round(480*h/w)));ok,jpg=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,80]);frames.append(jpg.tobytes())
cap.release();assert len(frames)>20
result={}
for name in ('original','slovo_world','slovo_compare'):
    session=Session('original',swap_hands=True) if name=='original' else LiveSession(include_body=name=='slovo_compare')
    measurements=[];hands=0;answers=0
    try:
        for image in frames*2:
            t=time.perf_counter();out=session.process(image) if name=='original' else session.process(image,auto=True);measurements.append(time.perf_counter()-t)
            hands+=bool(out['hands']);answers+=bool(out.get('prediction') or out.get('comparison'))
    finally:session.close()
    result[name]={'frames':len(measurements),'frames_with_hands':hands,'predictions':answers,'fps':round(len(measurements)/sum(measurements),1),
                  'mean_ms':round(float(np.mean(measurements))*1000,1),'median_ms':round(float(np.median(measurements))*1000,1),'p95_ms':round(float(np.percentile(measurements,95))*1000,1)}
print(json.dumps({'sample':'train-school.mp4, repeated twice, image width 480, JPEG quality 80',
 'method':'session.process sequential wall time; CPU; no browser/camera/network; startup excluded; not accuracy', 'result':result},ensure_ascii=False,indent=2))
