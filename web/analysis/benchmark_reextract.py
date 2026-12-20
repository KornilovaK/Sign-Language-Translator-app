"""CPU timing and raw slot transitions on local train clips; does not modify coordinates."""
import time,json
import cv2,mediapipe as mp,numpy as np
from analysis.audit_train_quality import OUT, DATA
from preprocessing.slovo_data import ROOT
V=mp.tasks.vision
def run(path,with_pose):
    start=time.perf_counter()
    def options(name):return mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models'/name))
    common=dict(running_mode=V.RunningMode.VIDEO)
    hands=V.HandLandmarker.create_from_options(V.HandLandmarkerOptions(base_options=options('hand_landmarker.task'),num_hands=2,**common))
    pose=V.PoseLandmarker.create_from_options(V.PoseLandmarkerOptions(base_options=options('pose_landmarker_lite.task'),**common)) if with_pose else None
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(5)
    n=0
    sides=[]
    while True:
        ok,frame=cap.read()
        if not ok:break
        h,w=frame.shape[:2]
        x=cv2.resize(frame,(720,round(h*720/w)))
        im=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(x,cv2.COLOR_BGR2RGB))
        ts=round(n*1000/fps)
        pred=hands.detect_for_video(im,ts)
        if pose:pose.detect_for_video(im,ts)
        sides.append([c[0].category_name for c in pred.handedness])
        n+=1
    cap.release()
    hands.close()
    if pose:pose.close()
    return dict(uid=path.stem,pose=with_pose,frames=n,seconds=time.perf_counter()-start,
                visible=sum(bool(x) for x in sides),switches=sum(len(a)==len(b)==1 and a!=b for a,b in zip(sides,sides[1:])))
if __name__=='__main__':
    rows=json.loads((OUT/'clips.json').read_bytes())
    files={p.stem:p for p in DATA.parent.rglob('*.mp4')}
    sel=[r for r in rows if r['video_id'] in files and r['video_id'].startswith(('7ca3a0','1249c5','446d1b','07ebf5','bdc8dd','66494f','af99fe','9c893a'))]
    results=[]
    print(mp.__version__,len(sel),flush=True)
    for with_pose in [False,True]:
        for r in sel:
            out=run(files[r['video_id']],with_pose)
            results.append(out)
            print(out,flush=True)
            (OUT/'cpu-benchmark.json').write_text(json.dumps(results,indent=2))
