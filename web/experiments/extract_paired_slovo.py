"""Extract paired image/world hand landmarks on exactly the same decoded frames.

No filtered frames; zeros indicate a missing hand, with an explicit per-hand mask.
Files and metadata remain in the ignored local dataset directory.
"""
import argparse, json, time
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/slovo-extended'
OUT=DATA/'paired-features'
MODEL=ROOT/'models/hand_landmarker.task'

def extract(row):
    path=DATA/'videos'/f'{row["video_id"]}.mp4'
    out=OUT/f'{row["video_id"]}.npz'
    if out.exists():
        with np.load(out,allow_pickle=False) as d:
            if d['image_xyz'].shape == d['world_xyz'].shape and d['present'].shape == d['image_xyz'].shape[:2] and bool(d['mirrored']):
                return {'status':'cached','frames':len(d['present']),'frames_with_hands':int(d['present'].any(axis=1).sum())}
        raise ValueError('Cached feature invalid')
    cap=cv2.VideoCapture(str(path)); fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps<=0:
        cap.release();raise ValueError('Cannot read video or FPS')
    options=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2)
    worlds=[];images=[];masks=[];timestamps=[];duplicates=0
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok,frame=cap.read()
                if not ok:break
                frame=cv2.flip(frame,1);h,w=frame.shape[:2]
                frame=cv2.resize(frame,(480,max(1,round(480*h/w))))
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                ts=max(round(len(worlds)*1000/fps),timestamps[-1]+1 if timestamps else 0)
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),ts)
                world=np.zeros((2,21,3),np.float32);image=np.zeros_like(world);present=np.zeros(2,bool)
                if not (len(result.handedness)==len(result.hand_world_landmarks)==len(result.hand_landmarks)):
                    raise ValueError('Mismatched detector arrays')
                for side,wl,il in zip(result.handedness,result.hand_world_landmarks,result.hand_landmarks):
                    label=side[0].category_name
                    if label not in ('Left','Right'):continue
                    i=0 if label=='Left' else 1
                    if present[i]: duplicates+=1;continue
                    world[i]=[[p.x,p.y,p.z] for p in wl];image[i]=[[p.x,p.y,p.z] for p in il];present[i]=True
                worlds.append(world);images.append(image);masks.append(present);timestamps.append(ts)
    finally:cap.release()
    if not worlds:raise ValueError('No frames')
    world=np.stack(worlds);image=np.stack(images);present=np.stack(masks)
    if not np.isfinite(world).all() or not np.isfinite(image).all():raise ValueError('Nonfinite coordinates')
    np.savez_compressed(out,world_xyz=world,image_xyz=image,present=present,timestamp_ms=np.array(timestamps),source_fps=fps,mirrored=True,hand_order=np.array(['Left','Right']))
    return {'status':'extracted','frames':len(present),'frames_with_hands':int(present.any(axis=1).sum()),'duplicate_handedness':duplicates}

def main():
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=999999);a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    rows=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))['samples'];report=[];start=time.monotonic()
    for i,row in enumerate(rows[a.start:a.stop],a.start+1):
        try:info=extract(row)
        except Exception as exc:info={'status':'error','error':str(exc)}
        report.append({'video_id':row['video_id'],**info})
        if i%20==0 or i==min(a.stop,len(rows)):print(f'{i}/{len(rows)} errors {sum(x["status"]=="error" for x in report)} seconds {time.monotonic()-start:.1f}',flush=True)
    (DATA/f'paired-extraction-{a.start}-{min(a.stop,len(rows))}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    if any(r['status']=='error' for r in report):raise SystemExit('Extraction errors; see report')
if __name__=='__main__':main()
