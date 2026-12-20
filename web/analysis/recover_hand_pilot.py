"""Diagnostic only, no writes into the training set."""
import cv2, mediapipe as mp,json
from analysis.audit_train_quality import DATA, OUT
from preprocessing.slovo_data import ROOT

def main():
    results=[]
    for prefix in ['07ebf5','446d1b']:
        file=next((DATA/'audit-videos').glob(prefix+'*.mp4'))
        for crop in (False,True):
            cap=cv2.VideoCapture(str(file))
            fps=cap.get(5)
            cfg=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/hand_landmarker.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2)
            n=upper=both=0
            with mp.tasks.vision.HandLandmarker.create_from_options(cfg) as model:
                while True:
                    ok,im=cap.read()
                    if not ok:break
                    h,w=im.shape[:2]
                    x,y=(int(.42*w),0) if crop else (0,0)
                    view=im[:int(.72*h),x:] if crop else im
                    a,b=view.shape[:2]
                    view=cv2.resize(view,(720,round(a*720/b)))
                    res=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(view,cv2.COLOR_BGR2RGB)),round(n*1000/fps))
                    pts=[((p[0].x*b+x)/w,p[0].y*a/h) for p in res.hand_landmarks]
                    upper+=int(any(.48<u<.95 and v<.72 for u,v in pts))
                    both+=int(len(pts)==2)
                    n+=1
            cap.release()
            results.append(dict(uid=file.stem,crop=crop,frames=n,upper=upper,both=both))
            print(results[-1],flush=True)
    (OUT/'pilot.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
