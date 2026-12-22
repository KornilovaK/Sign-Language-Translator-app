"""Paired validation report. Resample signer IDs jointly across models and seeds."""
import argparse
from itertools import combinations
import json
import numpy as np
from run_overnight import DATA,save
from training.series_f import MODELS


def compare(smoke=False):
    root = DATA/'runs'/('F_smoke' if smoke else 'F')
    from pathlib import Path
    import os
    stores = [DATA/'series-d']+ [DATA.parents[2]/folder/'data/slovo-full-study/series-d' for folder in ('Slovo-E','Slovo-D')]
    if os.getenv('SLOVO_F_STORE'):
        stores.insert(0,Path(os.environ['SLOVO_F_STORE']))
    store = next(p for p in stores if (p/'config.json').exists())
    rows = json.loads((store/'val.json').read_bytes())
    off = np.load(store/'val_offsets.npy')
    touched = np.zeros(len(rows),bool)
    with np.load(DATA/'series-f/val.npz') as z:
        touched[np.searchsorted(off,z['frames'],'right')-1] = True
    if smoke:
        rows,touched = rows[:64],touched[:64]
    y = np.array([r['target'] for r in rows])
    ids = [r['video_id'] for r in rows]
    _,groups = np.unique([r['signer'] for r in rows],return_inverse=True)
    results = {}
    for f in sorted(root.glob('*/summary.json')):
        runs = json.loads(f.read_bytes())
        if not MODELS.keys()<=runs.keys():
            continue
        preds = []
        for name in MODELS:
            path = f.parent/runs[name]['path']
            pred = json.loads((path/'best_val.json').read_bytes())['predictions']
            assert ids==[p['video_id'] for p in pred] and np.array_equal(y,[p['target'] for p in pred])
            preds.append([p['prediction'] for p in pred])
        results[f.parent.name] = np.asarray(preds)
    if not results:
        raise ValueError('Need at least one complete five-arm F run')
    a = np.stack(list(results.values()))
    k = len(json.loads((store/'config.json').read_bytes())['labels'])
    def macro(w):
        support = np.bincount(y,weights=w,minlength=k)
        def f1(p):
            denom = support+np.bincount(p,weights=w,minlength=k)
            return (2*np.bincount(y,weights=w*(p==y),minlength=k)/np.maximum(denom,1)).mean()
        return np.array([[f1(p) for p in seed] for seed in a])
    point = macro(np.ones(len(y)))
    rng = np.random.default_rng(581)
    count = groups.max()+1
    draws = np.array([macro(w[groups]).mean(0) for w in
                      rng.multinomial(count,np.ones(count)/count,50 if smoke else 2000)])
    out = dict(seeds=list(results),touched=int(touched.sum()),macro_f1=point.tolist(),
               order=list(MODELS),pairs={})
    for i,j in combinations(range(len(MODELS)),2):
        win = (a[:,i]!=y)&(a[:,j]==y)
        loss = (a[:,i]==y)&(a[:,j]!=y)
        out['pairs'][f'F{j}-F{i}'] = dict(delta_pp=((point[:,j]-point[:,i])*100).tolist(),
            ci_pp=np.percentile((draws[:,j]-draws[:,i])*100,[2.5,97.5]).tolist(),
            gained=win[:,touched].sum(1).tolist(),lost=loss[:,touched].sum(1).tolist(),
            unaffected_net=(win[:,~touched].sum(1)-loss[:,~touched].sum(1)).tolist())
    save(root/'paired_val.json',out)
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    compare(parser.parse_args().smoke)
