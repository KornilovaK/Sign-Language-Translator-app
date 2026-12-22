"""Nested uncertainty estimates for MLP repairs. Units: mm. No video training."""
from itertools import combinations
import json
import numpy as np
import torch
from catboost import CatBoostClassifier
from analysis.selective_xyz import DIR, CACHE, ROOT, inner
from analysis.world_risk import fit

DEST = DIR/'components'
PARTS = ('hand','wrist','thumb','index','middle','ring','little','xy','depth')


def distances(delta, length):
    """Worst frame mean per region. Validity determined by gap length only."""
    xyz = np.linalg.norm(delta,axis=-1)
    fingers = xyz[:,:,1:].reshape(len(delta),3,5,4).mean(-1)
    values = np.concatenate((xyz.mean(-1,keepdims=True),xyz[:,:,:1],fingers,
                             np.linalg.norm(delta[...,:2],axis=-1).mean(-1,keepdims=True),
                             np.abs(delta[...,2]).mean(-1,keepdims=True)),axis=2)
    return (values*(np.arange(3)<length[:,None])[...,None]).max(1)


def prepare():
    DEST.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with np.load(CACHE) as z, np.load(ROOT/'oof.npz') as o:
        data = dict(z)
        folds,keep = o['folds'],o['keep']
    assert not np.any(keep & (data['kind']=='video'))
    for i,j in combinations(range(5),2):
        path = DEST/f'pair{i}{j}.npz'
        held = (folds==i)|(folds==j)
        a,b = np.flatnonzero(keep & ~held),np.flatnonzero(keep & held)
        assert not set(data['signer'][a]) & set(data['signer'][b])
        if not path.exists():
            ridge,mlp = inner(data,a,b,42+5*i+j,pair_only=True)
            delta = distances(ridge-mlp,data['length'][b])
            bad = distances(mlp-data['target'][b],data['length'][b])>10
            with np.load(DIR/f'inner{i}{j}.npz') as prior:
                assert np.array_equal(b,prior['index'])
                assert np.array_equal(bad[:,0],prior['bad'][:,2])
            np.savez(path,index=b,delta=delta,bad=bad)
        print('pair',i,j,flush=True)


def train():
    with np.load(CACHE) as z, np.load(ROOT/'oof.npz') as o:
        x,folds,keep = z['features'][:,0,1:13],o['folds'],o['keep']
    for i in range(5):
        tr = np.flatnonzero(keep & (folds!=i))
        delta = np.full((len(x),len(PARTS)),np.nan,dtype='f')
        bad = np.full(delta.shape,-1,dtype=int)
        for j in range(5):
            if j==i:
                continue
            with np.load(DEST/f'pair{min(i,j)}{max(i,j)}.npz') as z:
                idx = z['index']
                use = folds[idx]==j
                delta[idx[use]],bad[idx[use]] = z['delta'][use],z['bad'][use]
        assert np.isfinite(delta[tr]).all() and (bad[tr]>=0).all()
        for name,features in [('base',x),('plus',np.column_stack((x,delta)))]:
            for k,part in enumerate(PARTS):
                model = fit(features[tr],bad[tr,k])
                model.save_model(str(DEST/f'{name}_{part}_{i}.cbm'))
        print('trained',i,flush=True)


def confidence(features,ridge,mlp,length,folds,mode='plus'):
    """Per-interval confidence ordered as PARTS. Does not use hidden targets."""
    x = features[:,0,1:13]
    if mode=='plus':
        x = np.column_stack((x,distances(ridge-mlp,length)))
    elif mode!='base':
        raise ValueError(mode)
    p = np.full((len(x),len(PARTS)),np.nan)
    for i in np.unique(folds):
        ix = folds==i
        for j,part in enumerate(PARTS):
            gate = CatBoostClassifier()
            gate.load_model(str(DEST/f'{mode}_{part}_{i}.cbm'))
            p[ix,j] = gate.predict_proba(x[ix],thread_count=1)[:,1]
    assert np.isfinite(p).all()
    return 1-p


def metrics(y,p):
    order = np.argsort(p)
    end = np.r_[np.diff(p[order])!=0,True]
    counts = np.arange(1,len(y)+1)[end]
    risk = np.cumsum(y[order])[end]/counts
    sel = p<=.1
    return dict(brier=float(np.mean((y-p)**2)),aurc=float(np.diff(np.r_[0,counts])@risk/len(y)),
                accepted=int(sel.sum()),failed=int(y[sel].sum()),total_bad=int(y.sum()),
                risk70=float(risk[np.searchsorted(counts,.7*len(y))]))


def evaluate(data,folds,ridge,mlp,tag):
    from analysis.adaptive_report import bootstrap
    n = data['length']
    err = distances(mlp-data['target'],n)
    y = err>10
    scores = {m:1-confidence(data['features'],ridge,mlp,n,folds,m) for m in ('base','plus')}
    if tag=='pilot':
        with np.load(DIR/'pilot.npz') as z:
            assert np.allclose(z['mlp'],scores['base'][:,0])
    report = {}
    for g in np.unique(data['kind']):
        ix = data['kind']==g
        ci = bootstrap(data['signer'][ix])
        row = report[g] = dict(n=int(ix.sum()),ids=len(set(data['signer'][ix])))
        for k,part in enumerate(PARTS):
            a,b = [p[ix,k] for p in scores.values()]
            t = y[ix,k]
            row[part] = dict(base=metrics(t,a),plus=metrics(t,b),
                             delta_brier=ci((b-t)**2-(a-t)**2))
        # Compare shared and individual masks at a fixed threshold, only fingers.
        for name,p in scores.items():
            hand = p[ix,0:1]<=.1
            fingers = p[ix,2:7]<=.1
            bad = y[ix,2:7]
            # Compare with identical finger budget, averaging tied boundary scores.
            budget = int(hand.sum()*5)
            risk = p[ix,2:7]
            cut = np.partition(risk.ravel(),budget-1)[budget-1] if budget else -1
            lower,ties = risk<cut,risk==cut
            frac = (budget-lower.sum())/max(1,ties.sum())
            matched = (lower&bad).sum()+frac*(ties&bad).sum()
            row[name+'_mask'] = dict(matched_failed=float(matched),shared=int(hand.sum()*5),shared_failed=int((hand&bad).sum()),
                separate=int(fingers.sum()),separate_failed=int((fingers&bad).sum()),
                extra=int((~hand&fingers).sum()),extra_failed=int((~hand&fingers&bad).sum()),
                withheld=int((hand&~fingers).sum()),withheld_bad=int((hand&~fingers&bad).sum()))
    np.savez(DEST/f'{tag}.npz',parts=PARTS,errors=err,confidence=1-scores['plus'],
             baseline_confidence=1-scores['base'],uid=data['uid'],side=data['side'],
             start=data['start'],length=n,kind=data['kind'],folds=folds)
    (DEST/f'{tag}.json').write_text(json.dumps(report,indent=2,allow_nan=False))


def expanded():
    from analysis.xyz_curves import evaluate as predict
    from analysis.video_expand import DEST as video
    with np.load(CACHE) as z,np.load(ROOT/'oof.npz') as o:
        mapping = dict(zip(z['signer'],o['folds']))
    with np.load(video/'expanded.npz') as z:
        d = dict(z)
    folds = np.array([mapping.get(s,0) for s in d['signer']])
    pair = predict(d,folds,return_pair=True)
    evaluate(d,folds,*pair,'expanded')


if __name__=='__main__':
    import sys
    if '--expanded' in sys.argv:
        expanded()
    else:
        prepare()
        train()
        with np.load(CACHE) as z,np.load(ROOT/'oof.npz') as o:
            evaluate(dict(z),o['folds'],o['ridge'],o['mlp'],'pilot')
