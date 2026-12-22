"""Cross-fit failure risk by signer. Real gaps have no target labels."""
import json
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score,brier_score_loss
from sklearn.model_selection import GroupKFold
from analysis.world_controls import DEST,FEATURES
from analysis.adaptive_report import bootstrap


def match(x,real,signer):
    # Unique controls, exact duration. No target errors or predictions in matching.
    remaining = ~real
    cols = [1,2,3,9,10,11]
    scale = x[remaining][:,cols].std(0).clip(1e-6)
    z = x[:,cols]/scale
    matched = []
    for i in np.flatnonzero(real):
        candidates = np.flatnonzero(remaining & (x[:,0]==x[i,0]) & (signer!=signer[i]))
        dist = ((z[candidates]-z[i])**2).sum(1)
        j = candidates[dist.argmin()]
        remaining[j] = False
        matched.append(j)
    return np.array(matched)


def fit(x,y):
    model = CatBoostClassifier(iterations=120,depth=5,learning_rate=.08,random_seed=42,
                               thread_count=2,allow_writing_files=False,verbose=False)
    return model.fit(x,y)


def train():
    with np.load(DEST/'controls.npz') as z:
        uid,s,start,side,kind,x,e,proposals = [z[k] for k in
            ('uid','signer','start','side','kind','x','errors','proposals')]
    real = kind=='real'
    assert np.isnan(e[real]).all() and np.isfinite(e[~real]).all()
    y = e[:,1,1]>10
    scores = np.full(len(x),np.nan)
    vanilla = scores.copy()
    for a,b in GroupKFold(5).split(x,groups=s):
        assert not set(s[a]) & set(s[b])
        for dest,mask in [(scores,~real),(vanilla,kind=='random')]:
            train_idx = a[mask[a]]
            dest[b] = fit(x[train_idx],y[train_idx]).predict_proba(x[b],thread_count=2)[:,1]
    assert np.isfinite(scores).all()
    model = fit(x[~real],y[~real])
    model.save_model(str(DEST/'risk.cbm'))
    matched = match(x,real,s)
    result = dict(features=FEATURES)
    for name,idx in [('random',kind=='random'),('fast',kind=='fast'),('matched',matched),('real',real)]:
        a = x[idx]
        risk = scores[idx]
        summary = dict(n=len(a),lengths=np.bincount(a[:,0].astype(int),minlength=4)[1:].tolist(),
                       median=np.median(a,axis=0).tolist())
        if name!='real':
            sub = e[idx]
            ci = bootstrap(s[idx])
            summary.update(mpjpe=[ci(v) for v in sub[:,:,0].T],z_mae=[ci(v) for v in sub[:,:,2].T],
                           delta_z=ci(sub[:,1,2]-sub[:,0,2]),delta_xyz=ci(sub[:,1,0]-sub[:,0,0]),
                           failure=ci(y[idx]))
            for label,score in [('augmented',risk),('vanilla',vanilla[idx])]:
                summary[label]=dict(auc=roc_auc_score(y[idx],score),brier=brier_score_loss(y[idx],score),
                                    mean=float(score.mean()))
            summary['motion_auc']=roc_auc_score(y[idx],a[:,1])
        for limit in (.05,.1,.2):
            keep = risk<=limit
            entry = dict(n=int(keep.sum()),frames=int(a[keep,0].sum()))
            if name!='real' and keep.any():
                entry.update(failure=float(y[idx][keep].mean()),
                             motion_failure=float(y[idx][a[:,1].argsort()[:keep.sum()]].mean()))
            summary[str(limit)]=entry
        result[name]=summary
        print(name,len(a),summary['median'][:4],summary.get('delta_z'),summary['0.1'],flush=True)
    np.savez_compressed(DEST/'real.npz',uid=uid[real],start=start[real],side=side[real],
                        length=x[real,0].astype(int),risk=scores[real],guided=proposals[:,0],
                        depth_guided=proposals[:,1],matched_index=matched)
    np.savez_compressed(DEST/'scores.npz',augmented=scores,vanilla=vanilla)
    (DEST/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    train()
