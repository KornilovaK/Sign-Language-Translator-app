"""Paired natural validation and fixed synthetic stresses for completed RT jobs."""
import os
import json
import argparse
from pathlib import Path
from run_overnight import DATA, ROOT, save
import numpy as np
import torch
from training.rt_damage import Damage, ARMS


def report(smoke,seed):
    from training.slovo_runtime import Sequences,collate
    from training.variants import build_model
    from torch.utils.tensorboard import SummaryWriter
    import hashlib
    root=DATA/'runs'/('RT_smoke' if smoke else 'RT')/str(seed)
    summary=json.loads((root/'summary.json').read_bytes())
    profile=(DATA/'series-rt/profile.json').read_bytes()
    cfg=(Path(os.environ['SLOVO_SSL_STORE'])/'config.json').read_bytes()
    if json.loads(profile)['store']!=hashlib.sha256(cfg).hexdigest():
        raise ValueError('Wrong data')
    ds=Sequences('val')
    policy=Damage('RT3',json.loads(profile),ds.mean,ds.std)
    base=[ds[i] for i in range(64 if smoke else len(ds))]
    masks=np.array([1-float(x[:,220:222].bool().any(1).float().mean()) for x,r in base])
    gesture=np.array([r['label']!='no_event' for x,r in base])
    sets={'all':np.ones(len(base),bool),'natural_gap':gesture&(masks>=.2),
          'visible':gesture&(masks==0),'background':~gesture}
    # No checkpoint-specific randomness. Retain exact same eligible IDs for every arm.
    scenarios={}
    for empty in (False,True):
        for n in (2,6,12):
            stress=[]
            for i,(x,r) in enumerate(base):
                if not gesture[i]:continue
                trial=x.clone()
                if policy(trial,np.random.default_rng([203,i,n,int(empty)]),force=(empty,n)):
                    stress.append((i,trial,r))
            if stress:scenarios[('empty' if empty else 'one')+str(n)]=stress
    device='cpu' if smoke else 'cuda'
    torch.set_num_threads(2)
    out={}
    for arm in ARMS:
        if arm not in summary:continue
        path=root/summary[arm]['path']
        state=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
        digest=hashlib.sha256(cfg+b'D6'+profile+arm.encode()+b'-v1').hexdigest()
        if state['digest']!=digest or state['smoke']!=smoke or state['model_name']!='E2':
            raise ValueError(arm)
        net=build_model('E2',len(state['labels']),True,relations=True).to(device).eval()
        def correct(items):
            answers=[]
            with torch.inference_mode():
                for i in range(0,len(items),32):
                    x,l,y,_=collate(items[i:i+32])
                    answers.extend((net(x.to(device),l.to(device)).argmax(1).cpu()==y).tolist())
            return np.array(answers)
        net.load_state_dict(state['model'])
        clean=correct(base)
        item={'validation':summary[arm]['best_val'],'natural':{},'stress':{}}
        for key,m in sets.items():
            if m.any():item['natural'][key]=dict(n=int(m.sum()),top1=float(clean[m].mean()))
        for name,stress in scenarios.items():
            idx=np.array([i for i,x,r in stress])
            after=correct([(x,r) for i,x,r in stress])
            before=clean[idx]
            item['stress'][name]=dict(n=len(idx),clean=float(before.mean()),top1=float(after.mean()),
                drop_pp=float(100*(before.mean()-after.mean())),lost=int((before&~after).sum()),
                gained=int((~before&after).sum()))
        with SummaryWriter(str(path)) as writer:
            for key,metrics in item['stress'].items():
                for k,v in metrics.items():writer.add_scalar(f'stress/{key}/{k}',v,state['epoch'])
        out[arm]=item
        print(arm,json.dumps(item),flush=True)
    save(root/'robustness.json',out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--seed',type=int,default=20261220)
    args=p.parse_args()
    for k in ('SLOVO_RT','SLOVO_F','SLOVO_G'):os.environ.pop(k,None)
    store=os.getenv('SLOVO_RT_STORE') or next(str(d/'data/slovo-full-study/series-d') for d in
        (ROOT,ROOT.parent/'Slovo-E',ROOT.parent/'Slovo-D') if (d/'data/slovo-full-study/series-d/config.json').exists())
    os.environ.update(SLOVO_SSL_STORE=store,SLOVO_D='D6',SLOVO_SPLIT='v2')
    report(args.smoke,args.seed)
