"""Evaluate preprocessing hypotheses on the pilot train/validation only.

Never reads the previously evaluated pilot test split. Metrics use provisional
Android label mapping, not verified gesture meanings. No selection on test.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from ai_edge_litert.interpreter import Interpreter

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/slovo-experiment'
OUT=DATA/'diagnostics'
OUT.mkdir(exist_ok=True)
manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
rows=[r for r in manifest['samples'] if r['split'] in ('train','val') and (DATA/'features'/f'{r["video_id"]}.npz').exists()]
options=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/hand_landmarker.task')),
                                              running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2)

def extract():
    for i,row in enumerate(rows,1):
        out=OUT/f'{row["video_id"]}-unmirrored.npz'
        if out.exists():
            continue
        cap=cv2.VideoCapture(str(DATA/'videos'/f'{row["video_id"]}.mp4'))
        if not cap.isOpened(): raise ValueError('cannot open video: '+row['video_id'])
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps<=0: raise ValueError('invalid fps')
        world,image,mask=[],[],[]
        try:
            with mp.tasks.vision.HandLandmarker.create_from_options(options) as model:
                n=0
                while True:
                    ok, frame=cap.read()
                    if not ok:break
                    h,w=frame.shape[:2];frame=cv2.resize(frame,(480,max(1,round(480*h/w))))
                    frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                    result=model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=frame),round(n*1000/fps))
                    a=np.zeros((2,21,3),np.float32);b=np.zeros_like(a);p=np.zeros(2,bool)
                    for side,wld,img in zip(result.handedness,result.hand_world_landmarks,result.hand_landmarks):
                        name=side[0].category_name
                        if name not in ('Left','Right'):continue
                        j=0 if name=='Left' else 1
                        a[j]=[[q.x,q.y,q.z] for q in wld];b[j]=[[q.x,q.y,q.z] for q in img];p[j]=True
                    world.append(a);image.append(b);mask.append(p);n+=1
        finally:cap.release()
        if not world:raise ValueError('no frames: '+row['video_id'])
        np.savez_compressed(out,world_xyz=np.stack(world),image_xyz=np.stack(image),present=np.stack(mask))
        if i%10==0 or i==len(rows):print('unmirrored',i,'/',len(rows),flush=True)

def window(data,mask,mode,swap=False):
    x=data[mask.any(axis=1)]
    if len(x)<20:return None
    if swap:x=x[:,::-1,:]
    if mode=='uniform':ix=np.linspace(0,len(x)-1,20).round().astype(int);x=x[ix]
    elif mode=='first':x=x[:20]
    elif mode=='center':s=(len(x)-20)//2;x=x[s:s+20]
    elif mode=='last':x=x[-20:]
    return x.reshape(1,20,126).astype(np.float32)

def report():
    model=Interpreter(model_path=str(ROOT.parent/'android/hands/src/main/ml/model.tflite'))
    model.allocate_tensors(); inp=model.get_input_details()[0]['index'];out=model.get_output_details()[0]['index']
    ids=[0,2,12,1];lab=['я','ты','вы','школа']; results=[]
    # Identical videos for every comparison (>=20 frames detected both ways).
    valid=[]
    for row in rows:
        path=OUT/f'{row["video_id"]}-unmirrored.npz'
        if not path.exists():raise ValueError('extract unmirrored data first')
        with np.load(path,allow_pickle=False) as d: unmasked=int(d['present'].any(axis=1).sum())
        if unmasked>=20:valid.append(row)
    print('comparable clips',len(valid),'by split',{s:sum(r['split']==s for r in valid) for s in ('train','val')})
    for orientation in ('mirrored','unmirrored'):
      for swap in (False,True):
       for mode in ('uniform','first','center','last'):
        scores={s:{'count':0,'full_correct':0,'restricted_correct':0,'true_ranks':[]} for s in ('train','val')}
        confusion={s:np.zeros((4,16),int) for s in ('train','val')}
        for row in valid:
            p=(DATA/'features'/f'{row["video_id"]}.npz') if orientation=='mirrored' else (OUT/f'{row["video_id"]}-unmirrored.npz')
            with np.load(p,allow_pickle=False) as d:x=window(d['world_xyz'],d['present'],mode,swap)
            if x is None:raise ValueError('inconsistent comparable set')
            model.set_tensor(inp,x);model.invoke();p=model.get_tensor(out)[0]
            idx=ids.index(row['class_id']);split=row['split'];s=scores[split]
            s['count']+=1;s['full_correct']+=int(np.argmax(p)==row['class_id']);s['restricted_correct']+=int(ids[int(np.argmax(p[ids]))]==row['class_id'])
            s['true_ranks'].append(int(np.where(np.argsort(-p)==row['class_id'])[0][0])+1)
            confusion[split][idx,int(np.argmax(p))]+=1
        results.append({'orientation':orientation,'swap_hands':swap,'window':mode,'scores':scores,
                        'val_confusion_4x16':confusion['val'].tolist()})
    for r in results:
        s=r['scores']['val'];print(r['orientation'],'swap',r['swap_hands'],r['window'],'val restricted',s['restricted_correct'],'/',s['count'],'full',s['full_correct'],'/',s['count'])
    dest=OUT/'preprocessing-report.json'
    dest.write_text(json.dumps({'warning':'Exploratory train/val only. Label mapping unverified. Selection on validation requires fresh unseen test.',
                                'class_ids':dict(zip(lab,ids)),'results':results},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('saved',dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--extract',action='store_true');args=p.parse_args()
    if args.extract:extract()
    report()
