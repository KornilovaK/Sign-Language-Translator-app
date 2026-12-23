"""Paired G comparisons by validation clip, signer and class."""
import argparse
import json
import numpy as np
from training.logos import mapping,metrics
from run_overnight import DATA,save
from architectures.multitask import MODELS


def compare(smoke=False):
    root = DATA/'runs'/('G_smoke' if smoke else 'G')
    reference = None
    results = {}
    scores = {}
    for f in sorted(root.glob('*/summary.json')):
        runs = json.loads(f.read_bytes())
        if not MODELS.keys()<=runs.keys():
            continue
        by_arm = []
        for name in MODELS:
            path = f.parent/runs[name]['path']
            details = json.loads((path/'best_val.json').read_bytes())
            rows = details['predictions']
            keys = [(r['video_id'],r['signer'],r['target']) for r in rows]
            labels = list(details['classes'])
            if reference is None:
                reference = keys,labels
            assert reference==(keys,labels)
            by_arm.append([r['prediction'] for r in rows])
        results[f.parent.name] = np.asarray(by_arm)
        scores[f.parent.name] = {k:runs[k]['best_val'] for k in MODELS}
    if not results:
        raise ValueError('No complete set G0–G6')
    keys,labels = reference
    y = np.array([r[2] for r in keys])
    people,g = np.unique([r[1] for r in keys],return_inverse=True)
    pred = np.stack(list(results.values()))
    k = len(labels)
    def macro(weights):
        support = np.bincount(y,weights=weights,minlength=k)
        def f1(p):
            denom = support+np.bincount(p,weights=weights,minlength=k)
            return (2*np.bincount(y,weights=weights*(p==y),minlength=k)/np.maximum(denom,1)).mean()
        return np.array([[f1(p) for p in seed] for seed in pred])
    point = macro(np.ones(len(y)))
    rng = np.random.default_rng(581)
    n = len(people)
    draws = np.array([macro(w[g]).mean(0) for w in
                      rng.multinomial(n,np.ones(n)/n,50 if smoke else 2000)])
    out = dict(seeds=list(results),order=list(MODELS),metrics=scores,comparisons={})
    groups = mapping(labels)
    out['logos'] = {seed:{arm:metrics(y,p,groups) for arm,p in zip(MODELS,values)}
                    for seed,values in results.items()}
    for j in range(1,len(MODELS)):
        for i in {4:[0,1,2,3],6:[0,4,5]}.get(j,[0]):
            gain = (pred[:,j]==y).astype(int)-(pred[:,i]==y).astype(int)
            delta = 100*(point[:,j]-point[:,i])
            out['comparisons'][f'G{j}-G{i}'] = dict(
                delta_pp=delta.tolist(),mean_pp=float(delta.mean()),
                ci_pp=np.percentile(100*(draws[:,j]-draws[:,i]),[2.5,97.5]).tolist(),
                wins=(gain>0).sum(1).tolist(),losses=(gain<0).sum(1).tolist(),
                class_net={label:gain[:,y==idx].sum(1).tolist() for idx,label in enumerate(labels)
                           if (gain[:,y==idx]!=0).any()},
                signer_delta_top1_pp={s:(100*gain[:,g==idx].mean(1)).tolist() for idx,s in enumerate(people)})
    save(root/'paired_val.json',out)
    for name,r in out['comparisons'].items():
        print(name,round(r['mean_pp'],3),'pp',r['ci_pp'],r['wins'],r['losses'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    compare(parser.parse_args().smoke)
