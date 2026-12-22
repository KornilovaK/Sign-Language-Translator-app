"""Paired validation-only comparisons on changed clips, plus full validation."""
import json
from pathlib import Path
import numpy as np
from run_overnight import DATA,save


def main():
    root = DATA/'runs/D'
    runs = json.loads((root/'summary.json').read_bytes())
    store = DATA/'series-d'
    ids = [r['video_id'] for r in json.loads((store/'val.json').read_bytes())]
    off = np.load(store/'val_offsets.npy')
    flags = np.load(store/'val_flags.npy')
    masks = dict(fusion=(flags[:,:2]==2).any(1),accepted=flags[:,2:4].any(1),
                 swaps=flags[:,4].astype(bool),rejected=((flags[:,:2]==2)&(flags[:,2:4]==0)).any(1))
    subsets = {k:np.logical_or.reduceat(v,off[:-1]) for k,v in masks.items()}
    subsets['full'] = np.ones(len(ids),bool)
    correct = {}
    for name,r in runs.items():
        pred = json.loads((root/r['path']/'best_val.json').read_bytes())['predictions']
        assert ids==[p['video_id'] for p in pred]
        correct[name] = np.array([p['target']==p['prediction'] for p in pred])
    report = {}
    for a,b,k in [('D0','D1','full'),('D1','D2','fusion'),('D2','D6','full'),
                  ('D6','D3','fusion'),('D3','D4','rejected'),('D6','D4','accepted'),('D4','D5','swaps')]:
        if a not in correct or b not in correct:
            continue
        m = subsets[k]
        before,after = correct[a][m],correct[b][m]
        report[f'{a}_to_{b}'] = dict(subset=k,n=int(m.sum()),before=int(before.sum()),
                                     after=int(after.sum()),gained=int((~before&after).sum()),
                                     lost=int((before&~after).sum()))
    save(root/'paired_val.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
