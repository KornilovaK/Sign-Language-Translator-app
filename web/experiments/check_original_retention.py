"""Exploratory comparisons on original app dictionary clips, not an independent test."""
import json, subprocess, sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from experiments.trainable_model import load_dequantized

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/slovo-extended/original-dictionary'
OUT.mkdir(parents=True,exist_ok=True)
# Inferred from explicit dictionary switch statement, not ground truth of training set.
MAP={'i':0,'school':1,'you':2,'hello':3,'whatsup':4,'bye':5,'name':6,
     'how':7,'love':8,'hi':10,'may':11,'meet':13,'where':14,'study':15}
base=load_dequantized().eval(); tuned=load_dequantized().eval()
tuned.load_state_dict(torch.load(ROOT/'models/slovo-corrected-head.pt',map_location='cpu',weights_only=True)['state_dict'])
torch.set_num_threads(2)
records=[]
for name,target in MAP.items():
    p=OUT/f'{name}.npz'; clip=ROOT.parent/f'android/hands/src/main/res/raw/{name}.mp4'
    if not p.exists():
        subprocess.run([sys.executable,'-m','experiments.benchmark_world',str(clip),'--out',str(p),'--mirror'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    with np.load(p) as d:points=d['world_xyz'][d['present'].any(axis=1)]
    item={'video':name,'target_from_dictionary':target,'valid_frames':len(points)}
    if len(points)>=20:
        x=points[np.linspace(0,len(points)-1,20).round().astype(int),::-1].copy().reshape(1,20,126)
        with torch.no_grad():
            a=base(torch.from_numpy(x))[0].numpy();b=tuned(torch.from_numpy(x))[0].numpy()
        item.update(original=int(a.argmax()),finetuned=int(b.argmax()),original_correct=int(a.argmax())==target,finetuned_correct=int(b.argmax())==target)
    records.append(item)
    print(json.dumps(item,ensure_ascii=False),flush=True)
result={'warning':'dictionary examples are not verified model-training labels or independent signer test; these are exploratory single examples, not 16-class accuracy',
        'items':records,'counts':dict(Counter('usable' if 'original' in r else 'too_few_detected_frames' for r in records))}
(OUT/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
