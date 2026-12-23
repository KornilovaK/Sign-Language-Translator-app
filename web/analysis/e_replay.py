"""CPU replay of the top temporal models. Only validation, no test."""
import os
import io
import sys
import json
import zipfile
import torch
import numpy as np
os.environ.update(SLOVO_D='D6',SLOVO_SPLIT='v2')
from training.slovo_runtime import Sequences,collate,config
from training.variants import build_model
from preprocessing.slovo_data import DATA

@torch.inference_mode()
def replay(path):
    torch.set_num_threads(2)
    ds=Sequences('val')
    z=zipfile.ZipFile(path)
    summary=json.loads(z.read('E/summary.json'))
    models={}
    for key in ['E0','E1','E2']:
        state=torch.load(io.BytesIO(z.read('E/'+summary[key]['path']+'/best.pt')),map_location='cpu',weights_only=True)
        assert state['digest']==config()[1] and state['epoch']==summary[key]['best_epoch']
        model=build_model(key,999,geometry=True,relations=True)
        model.load_state_dict(state['model'])
        models[key]=model.eval()
    all_logits=[]
    for x,l,_,_ in torch.utils.data.DataLoader(ds,batch_size=32,collate_fn=collate):
        all_logits.append(torch.stack([m(x,l) for m in models.values()]).numpy())
    arr=np.concatenate(all_logits,axis=1)
    for key,p in zip(models,arr):
        expected=json.loads(z.read('E/'+summary[key]['path']+'/best_val.json'))['predictions']
        print(key,np.sum(p.argmax(1)!=[a['prediction'] for a in expected]),flush=True)
    np.savez(DATA/'E_logits.npz',logits=arr,ids=[a['video_id'] for a in ds.rows])

if __name__=='__main__':
    replay(sys.argv[1])
