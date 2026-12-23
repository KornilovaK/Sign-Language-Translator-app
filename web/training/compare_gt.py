"""Pair all available GT variants on the same validation clips and export plain E2."""
import argparse
import json
import numpy as np
import torch
from architectures.gt import GT
from architectures.skeleton_candidates import candidate
from training.logos import mapping,metrics
from run_overnight import DATA,save


def export(path,classes):
    state=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
    weights={k.removeprefix('backbone.'):v for k,v in state['model'].items() if k.startswith('backbone.')}
    model=candidate('attention',classes,np.zeros(225),np.ones(225))
    model.load_state_dict(weights,strict=True)
    out=dict(state,model=weights,trained_as=state['model_name'],model_name='E2')
    torch.save(out,path/'classifier.pt')


def compare(smoke):
    root=DATA/'runs'/('GT_smoke' if smoke else 'GT')
    reference=None
    scores={}
    predictions={}
    for f in sorted(root.glob('*/summary.json')):
        seed=f.parent.name
        scores[seed]={}
        predictions[seed]={}
        for arm,item in json.loads(f.read_bytes()).items():
            if arm not in GT:raise ValueError(arm)
            path=f.parent/item['path']
            data=json.loads((path/'best_val.json').read_bytes())
            keys=[(r['video_id'],r['target'],r['signer']) for r in data['predictions']]
            labels=list(data['classes'])
            if reference is None:reference=keys,labels
            if reference!=(keys,labels):raise ValueError('Validation mismatch')
            p=np.array([r['prediction'] for r in data['predictions']])
            predictions[seed][arm]=p
            y=np.array([r[1] for r in keys])
            scores[seed][arm]=dict(val=item['best_val'],logos=metrics(y,p,mapping(labels)))
            export(path,len(labels))
    if reference is None:raise ValueError('Run GT first')
    people,g=np.unique([r[2] for r in keys],return_inverse=True)
    k=len(labels)
    def f1(p,w):
        denom=np.bincount(y,weights=w,minlength=k)+np.bincount(p,weights=w,minlength=k)
        return (2*np.bincount(y,weights=w*(y==p),minlength=k)/np.maximum(denom,1e-15))[np.bincount(y,minlength=k)>0].mean()
    rng=np.random.default_rng(581)
    draws=rng.exponential(size=(50 if smoke else 2000,len(people)))
    summary={}
    for seed,models in predictions.items():
        summary[seed]={}
        for arm,p in models.items():
            summary[seed][arm]=np.array([f1(p,w[g]) for w in draws])
    out=dict(scores=scores,pairs={})
    for arm in GT:
        for base in ['GT0']+{'GT4':['GT1','GT2','GT3'],'GT6':['GT4','GT5'],'GT9':['GT6','GT7','GT8']}.get(arm,[]):
            seeds=[s for s,v in predictions.items() if arm in v and base in v]
            if not seeds or base==arm:continue
            diff=np.stack([summary[s][arm]-summary[s][base] for s in seeds])
            gain=np.stack([(predictions[s][arm]==y).astype(int)-(predictions[s][base]==y).astype(int) for s in seeds])
            delta=[100*(scores[s][arm]['val']['macro_f1']-scores[s][base]['val']['macro_f1']) for s in seeds]
            pair=arm+'-'+base
            out['pairs'][pair]=dict(seeds=seeds,delta_pp=delta,mean_pp=float(np.mean(delta)),
                ci_pp=np.percentile(100*diff.mean(0),[2.5,97.5]).tolist(),
                gains=(gain>0).sum(1).tolist(),losses=(gain<0).sum(1).tolist(),
                signer_delta_pp={s:(100*gain[:,g==i].mean(1)).tolist() for i,s in enumerate(people)})
            print(pair,round(float(np.mean(delta)),3),'pp',out['pairs'][pair]['ci_pp'])
    save(root/'paired_val.json',out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    compare(p.parse_args().smoke)
