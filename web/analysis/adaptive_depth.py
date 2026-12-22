"""Choose depth threshold on training signers only, then refit the risk gate."""
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,brier_score_loss
from analysis.world_risk import DEST,fit,match,FEATURES
from analysis.adaptive_report import bootstrap


def threshold(motion,errors):
    candidates = [0,5,10,15,20,25,30,40,1e6]
    return min(candidates,key=lambda t:np.where(motion>=t,errors[:,1,2],errors[:,0,2]).mean())


def run():
    with np.load(DEST/'controls.npz') as z:
        uid,s,start,side,kind,x,e,proposals = [z[k] for k in
            ('uid','signer','start','side','kind','x','errors','proposals')]
    real = kind=='real'
    motion = x[:,1]
    cut = np.zeros(len(s))
    risk = np.full(len(s),np.nan)
    thresholds = []
    for a,b in GroupKFold(5).split(x,groups=s):
        tr = a[~real[a]]
        t = threshold(motion[tr],e[tr])
        thresholds.append(t)
        cut[b] = t
        use = (motion[tr]>=t).astype(int)
        model = fit(x[tr],e[tr,use,1]>10)
        risk[b] = model.predict_proba(x[b],thread_count=2)[:,1]
    assert np.isfinite(risk).all()
    t = threshold(motion[~real],e[~real])
    model = fit(x[~real],e[~real,(motion[~real]>=t).astype(int),1]>10)
    model.save_model(str(DEST/'adaptive.cbm'))
    use = (motion>=cut).astype(int)
    errors = e[np.arange(len(x)),use]
    matched = match(x,real,s)
    report = dict(folds=thresholds,final_threshold=t,features=FEATURES)
    for key,idx in [('random',kind=='random'),('fast',kind=='fast'),('matched',matched),('real',real)]:
        part = dict(n=len(x[idx]),corrected=int(use[idx].sum()))
        if key!='real':
            ci = bootstrap(s[idx])
            y = errors[idx,1]>10
            part.update(z=ci(errors[idx,2]),mpjpe=ci(errors[idx,0]),
                        delta_z=ci(errors[idx,2]-e[idx,0,2]),auc=roc_auc_score(y,risk[idx]),
                        brier=brier_score_loss(y,risk[idx]),motion_auc=roc_auc_score(y,motion[idx]))
        for v in (.05,.1,.2):
            accept = risk[idx]<=v
            item = dict(n=int(accept.sum()),frames=int(x[idx,0][accept].sum()))
            if key!='real':
                item.update(failed=int(y[accept].sum()),motion_failed=int(y[motion[idx].argsort()[:accept.sum()]].sum()))
            part[str(v)] = item
        report[key] = part
    np.savez_compressed(DEST/'adaptive_real.npz',uid=uid[real],start=start[real],side=side[real],
                        length=x[real,0].astype(int),risk=risk[real],threshold=cut[real],
                        use_depth=use[real],world_xyz=proposals[np.arange(len(proposals)),use[real]])
    (DEST/'adaptive.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(thresholds,t)
    for k in ('random','fast','matched','real'):
        print(k,report[k])


if __name__=='__main__':
    run()
