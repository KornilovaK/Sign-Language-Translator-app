"""Extract pose on same mirrored/resized video frames as paired hand features."""
import argparse, json, time
from pathlib import Path
import cv2, mediapipe as mp, numpy as np

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data/slovo-extended'; OUT=DATA/'pose-features'
MODEL=ROOT/'models/pose_landmarker_lite.task'
def extract(r):
    out=OUT/f'{r["video_id"]}.npz'
    if out.exists():
        with np.load(out) as d: return {'status':'cached','frames':len(d['shoulders'])}
    paired=DATA/'paired-features'/f'{r["video_id"]}.npz'
    with np.load(paired) as x:timestamps=x['timestamp_ms']; n=len(timestamps)
    cap=cv2.VideoCapture(str(DATA/'videos'/f'{r["video_id"]}.mp4'))
    if not cap.isOpened():raise ValueError('bad video')
    options=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1)
    shoulders=[];vis=[];size=[]
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            for ts in timestamps:
                ok,frame=cap.read()
                if not ok:raise ValueError('video shorter than hand frames')
                frame=cv2.flip(frame,1);h,w=frame.shape[:2];size=[w,h];frame=cv2.resize(frame,(480,max(1,round(480*h/w))))
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                res=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),int(ts))
                p=np.zeros((2,3),np.float32);v=np.zeros(2,np.float32)
                if res.pose_landmarks:
                    for j,k in enumerate((11,12)):
                        point=res.pose_landmarks[0][k];p[j]=[point.x,point.y,point.z];v[j]=point.visibility or 0.
                shoulders.append(p);vis.append(v)
            if cap.read()[0]:raise ValueError('video longer than hand frames')
    finally:cap.release()
    np.savez_compressed(out,shoulders=np.stack(shoulders),visibility=np.stack(vis),frame_width=size[0],frame_height=size[1],timestamp_ms=timestamps,mirrored=True)
    return {'status':'extracted','frames':n,'visible_both':int(np.all(np.stack(vis)>=.5,axis=1).sum())}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int,default=240);a=ap.parse_args()
    OUT.mkdir(exist_ok=True); rows=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))['samples']; report=[];start=time.monotonic()
    for n,r in enumerate(rows[a.start:a.stop],a.start+1):
        try:info=extract(r)
        except Exception as e:info={'status':'error','error':str(e)}
        report.append({'video_id':r['video_id'],**info})
        if n%20==0 or n==min(a.stop,len(rows)):print(n,'/',len(rows),'errors',sum(x['status']=='error' for x in report),'seconds',round(time.monotonic()-start,1),flush=True)
    (DATA/f'pose-extraction-{a.start}-{min(a.stop,len(rows))}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    if any(x['status']=='error' for x in report):raise SystemExit('pose extraction failed')
if __name__=='__main__':main()
