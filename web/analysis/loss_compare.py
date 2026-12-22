"""Same clips, common onset eligibility, censored gaps flagged separately."""
import json
import numpy as np
from scipy.stats import wasserstein_distance
from analysis.loss_model import DEST,FEATURES,MODES,sample,align,onset


def events(eligible,visible,confirmed,anchor,clean):
    """Start only after a detected anchor. Stop when identity/reference is lost."""
    for t,s in zip(*np.nonzero(eligible & ~visible)):
        end = t
        while end<len(visible) and not visible[end,s] and anchor[end,s] and clean[end,s]:
            end += 1
        if end==t:
            continue
        complete = end<len(visible) and confirmed[end,s] and clean[end,s] and anchor[end,s]
        yield t,s,end-t if complete else 0


def distance(x,y,scale,weight=None):
    return np.array([wasserstein_distance(a,b,v_weights=weight)/k for a,b,k in zip(x.T,y.T,scale)])


def run():
    rows = sample()
    modes = {r['video_id']:MODES[i%3] for i,r in enumerate(rows)}
    with np.load(DEST/'tracks.npz') as z:
        uid,off,anchor,seen,conf,x,wrist,scale,span,valid = [z[k] for k in
            ('uid','off','anchor','seen','conf','x','wrist','scale','span','valid')]
    risk = np.load(DEST/'oof.npy')
    groups = {name:[] for name in ['real','random','video',*MODES]}
    counts = {k:[0,0] for k in ['clean',*MODES]}
    for i,u in enumerate(uid):
        if u not in modes:
            continue
        l,b = off[i:i+2]
        sl = slice(l,b)
        a,v,c = anchor[sl],seen[sl],conf[sl]
        elig = np.isfinite(risk[sl])
        for t,s,n in events(elig,v,c,a,np.ones_like(a)):
            groups['real'].append((l+t,s,n,i))
        for t,s in zip(*np.nonzero(elig & c)):
            groups['random'].append((l+t,s,0,i))
        pose = np.zeros((b-l,17,2))
        pose[:,15:17] = wrist[sl]
        for mode in [modes[u],'clean']:
            path = DEST/f'{u}-{mode}.npz'
            if mode=='clean' and not path.exists():
                continue
            with np.load(path) as z:
                _,dv,dc = align(z['wrist'][:,:,None,:],z['seen'],pose,valid[sl],scale[i],span[sl])
            ok = elig & c & onset(a,dv,dc)
            counts[mode][0] += int(ok.sum())
            counts[mode][1] += int((ok & ~dv).sum())
            if mode!='clean':
                for t,s,n in events(ok,dv,dc,a,c):
                    for key in (mode,'video'):
                        groups[key].append((l+t,s,n,i))
    assert len(list(DEST.glob('*-clean.npz')))==30
    report = dict(exposures=counts,features=FEATURES)
    def data(key):
        t,s,n,i = np.asarray(groups[key]).T
        return x[t,s],risk[t,s],n,i
    ref = data('real')[0]
    sd = data('random')[0].std(0).clip(1e-8)
    for name in [*groups,'model']:
        features,prob,dur,ids = data('random' if name=='model' else name)
        # Convert observed non-loss density to predicted loss density using odds.
        weights = prob/(1-prob) if name=='model' else np.ones(len(prob))
        d = distance(ref,features,sd,weights)
        result = dict(n=len(prob),clips=len(np.unique(ids)),mean=np.average(features,axis=0,weights=weights).tolist(),
                      distance=d.tolist(),avg_distance=float(d.mean()),
                      effective_n=float(weights.sum()**2/(weights@weights)))
        if name not in ('random','model'):
            result.update(complete=int((dur>0).sum()),one=int((dur==1).sum()),long=int((dur>3).sum()))
        report[name] = result
        print(name,len(prob),round(d.mean(),3),np.round(result['mean'][:4],3),result.get('complete'),result.get('one'))
    print(counts)
    np.savez_compressed(DEST/'events.npz',**{k:np.asarray(v) for k,v in groups.items()})
    (DEST/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
