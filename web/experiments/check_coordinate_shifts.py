"""Evaluate fixed artificial coordinate shifts on validation, not test.

This is a feature-level stress test: detection/cropping/camera changes are not simulated.
"""
import json
import numpy as np
import torch
from experiments import compare_coordinate_models as c

records=[]
for name,kind,aug in c.CONFIGS:
    d=c.arrays['val'];n=len(d[3]);cases={'original':(0,0),'right':(.12,0),'left':(-.12,0),'up':(0,-.12),'down':(0,.12)}
    for seed in c.SEEDS:
        ck=torch.load(c.ROOT/f'models/compare-{name}-seed{seed}.pt',map_location='cpu',weights_only=True)
        model=c.Net(254 if kind=='combined' else 128);model.load_state_dict(ck['state_dict']);model.eval()
        for case,(dx,dy) in cases.items():
            shift=np.tile(np.array([dx,dy],dtype=np.float32),(n,1))
            x=c.features(d[0],d[1],d[2],kind,shift)
            with torch.no_grad():prediction=model(torch.from_numpy(x)).argmax(1).numpy()
            records.append({'model':name,'seed':seed,'shift':case,'dx':dx,'dy':dy,'n':n,'correct':int((prediction==d[3]).sum())})
result={'warning':'artificial coordinate translations on validation, not image/video shifts; no landmark tracking/cropping simulated', 'records':records}
(c.OUT/'validation-shift-stress.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
for name,_,_ in c.CONFIGS:
    v=[x['correct'] for x in records if x['model']==name and x['shift']=='original'];s=[x['correct'] for x in records if x['model']==name and x['shift']!='original']
    print(name,'validation baseline',round(np.mean(v),1),'/51; shifted',round(np.mean(s),1),'/51')
