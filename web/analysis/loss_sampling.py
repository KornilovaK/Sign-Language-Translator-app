"""Generate masks from out-of-fold onset odds. Duration from other signers only."""
import json
import numpy as np
from analysis.loss_compare import events,distance,DEST


def run():
    with np.load(DEST/'tracks.npz') as z:
        s,off,anchor,seen,conf,x = [z[k] for k in ('signer','off','anchor','seen','conf','x')]
    risk = np.load(DEST/'oof.npy')
    with np.load(DEST/'events.npz') as z:
        real,pool = z['real'],z['random']
        video = z['video']
    lengths = []
    for i,(l,b) in enumerate(zip(off,off[1:])):
        for t,side,n in events(np.isfinite(risk[l:b]),seen[l:b],conf[l:b],anchor[l:b],np.ones_like(anchor[l:b])):
            if n:
                lengths.append((i,n))
    ix,d = np.asarray(lengths).T
    choices = {u:d[s[ix]!=u] for u in np.unique(s)}
    t,k,_,i = pool.T
    odds = risk[t,k]/(1-risk[t,k])
    controls = x[t,k]
    ref = x[real[:,0],real[:,1]]
    sd = controls.std(0).clip(1e-8)
    runs = {}
    for method,weights in [('uniform',np.ones_like(odds)),('model',odds)]:
        rng = np.random.default_rng(581)
        scores = []
        for repeat in range(100):
            order = np.argsort(rng.exponential(size=len(weights))/weights)
            blocked = set()
            selected = []
            for j in order:
                start,side,clip = t[j],k[j],i[j]
                n = int(rng.choice(choices[s[clip]]))
                if start+n>=off[clip+1] or not conf[start-1:start+n+1,side].all():
                    continue
                if any((r,side) in blocked for r in range(start-1,start+n+1)):
                    continue
                blocked.update((r,side) for r in range(start,start+n))
                selected.append((start,side,n,clip))
                if len(selected)==len(ref):
                    break
            assert len(selected)==len(ref)
            a,b,n,c = np.asarray(selected).T
            scores.append([distance(ref,x[a,b],sd).mean(),(n==1).mean()])
            if repeat==0:
                np.savez_compressed(DEST/f'masks_{method}.npz',clip=c,start=a-off[c],side=b,length=n)
        runs[method]=np.mean(scores,axis=0).tolist()
    rng = np.random.default_rng(581)
    scores = []
    for _ in range(100):
        a,b,_,_ = video[rng.choice(len(video),len(ref),replace=False)].T
        scores.append(distance(ref,x[a,b],sd).mean())
    runs["video_distance"] = float(np.mean(scores))
    print(runs)
    (DEST/'sampling.json').write_text(json.dumps(runs,indent=2))


if __name__=='__main__':
    run()
