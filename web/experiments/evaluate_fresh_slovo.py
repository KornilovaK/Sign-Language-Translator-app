"""One fresh signer-disjoint evaluation of fixed preprocessing and model candidates.

This held-out set must not be used to choose hyperparameters or preprocessing.
Results are preliminary: labels are from the mirror, Android class map unverified.
"""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from experiments.trainable_model import load_dequantized

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/slovo-experiment'
TEST=DATA/'fresh-test'
old=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
manifest=json.loads((TEST/'manifest.json').read_text(encoding='utf8'))
known={r['signer_id'] for r in old['samples']}
rows=manifest['samples']
assert not (known & {r['signer_id'] for r in rows}), 'Fresh signer overlaps pilot'

torch.set_num_threads(2)
lite=Interpreter(model_path=str(ROOT.parent/'android/hands/src/main/ml/model.tflite'));lite.allocate_tensors()
pt_base=load_dequantized().eval()
candidate=load_dequantized().eval()
ckpath=ROOT/'models/slovo-corrected-head.pt'
ck=torch.load(ckpath,map_location='cpu',weights_only=True)
assert ck['preprocessing']=={'mirrored':True,'swap_hands':True,'window':'uniform_detected_20'}
candidate.load_state_dict(ck['state_dict'])
options=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/hand_landmarker.task')),
                                               running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=2)
ids=[0,2,12,1]
by_method={name:[] for name in ['lite_mirrored_original_order','lite_mirrored_swap','pytorch_mirrored_swap','finetuned_mirrored_swap']}
records=[]; t0=time.monotonic()
for n,row in enumerate(rows,1):
    path=TEST/f'{row["video_id"]}.mp4';cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps<=0:raise RuntimeError('Invalid video '+str(path))
    frames=[];mask=[];ts=[]
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok,frame=cap.read()
                if not ok:break
                frame=cv2.flip(frame,1);h,w=frame.shape[:2];frame=cv2.resize(frame,(480,max(1,round(480*h/w))))
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                timestamp=max(round(len(frames)*1000/fps),ts[-1]+1 if ts else 0);ts.append(timestamp)
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),timestamp)
                xyz=np.zeros((2,21,3),np.float32);present=np.zeros(2,bool)
                for side,hand in zip(result.handedness,result.hand_world_landmarks):
                    name=side[0].category_name
                    if name not in ('Left','Right'):continue
                    j=0 if name=='Left' else 1
                    xyz[j]=[[p.x,p.y,p.z] for p in hand];present[j]=True
                frames.append(xyz);mask.append(present)
    finally:cap.release()
    if not frames:raise RuntimeError('No decoded frames '+str(path))
    xyz=np.stack(frames);mask=np.stack(mask);valid=xyz[mask.any(1)]
    np.savez_compressed(TEST/f'{row["video_id"]}-world.npz',world_xyz=xyz,present=mask,timestamps_ms=np.array(ts),fps=fps,mirrored=True)
    scores={}; target=row['class_id']
    if len(valid)>=20:
        selected=valid[np.linspace(0,len(valid)-1,20).round().astype(int)]
        plain=selected.reshape(1,20,126).astype(np.float32)
        swapped=selected[:,::-1,:].reshape(1,20,126).copy().astype(np.float32)
        for name,x in [('lite_mirrored_original_order',plain),('lite_mirrored_swap',swapped)]:
            lite.set_tensor(lite.get_input_details()[0]['index'],x);lite.invoke();scores[name]=lite.get_tensor(lite.get_output_details()[0]['index'])[0]
        with torch.no_grad():
            scores['pytorch_mirrored_swap']=pt_base(torch.from_numpy(swapped))[0].numpy()
            scores['finetuned_mirrored_swap']=candidate(torch.from_numpy(swapped))[0].numpy()
    for name in by_method:
        p=scores.get(name)
        by_method[name].append({'label':row['label'],'target':target,'signer_id':row['signer_id'],
          'eligible':p is not None,'full16_correct':bool(p is not None and int(np.argmax(p))==target),
          'restricted4_correct':bool(p is not None and ids[int(np.argmax(p[ids]))]==target)})
    records.append({'video_id':row['video_id'],'label':row['label'],'frames':len(frames),'detected_frames':len(valid)})
    if n%5==0 or n==len(rows):print('fresh test',n,'/',len(rows),flush=True)

summary={}
for name,items in by_method.items():
    summary[name]={'all_videos':len(items),'usable':sum(i['eligible'] for i in items),
      'full16_correct':sum(i['full16_correct'] for i in items),
      'restricted4_correct':sum(i['restricted4_correct'] for i in items),
      'by_class':{label:{'total':sum(i['label']==label for i in items),
          'usable':sum(i['label']==label and i['eligible'] for i in items),
          'full16_correct':sum(i['label']==label and i['full16_correct'] for i in items),
          'restricted4_correct':sum(i['label']==label and i['restricted4_correct'] for i in items)} for label in ['я','ты','вы','школа']}}
report={'participants':len({r['signer_id'] for r in rows}),'samples':len(rows),
 'warning':'fresh test after validation-based preprocessing and checkpoint selection; mapping provisional; no continuous/live evaluation',
 'checkpoint_sha256':hashlib.sha256(ckpath.read_bytes()).hexdigest(),'summary':summary,'records':records}
(TEST/'fresh-test-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print('participants',report['participants'],'samples',len(rows),'elapsed',round(time.monotonic()-t0,1),'s')
for name,s in summary.items():print(name,s,flush=True)
