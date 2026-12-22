"""Compare cross-fitted residuals at identical acceptance, then refit risk for Ridge."""
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from analysis.learn_xyz import ROOT, CACHE, OUT
from analysis.world_risk import fit


def run():
    with np.load(CACHE) as data, np.load(ROOT/'oof.npz') as oof:
        x, y, n, signer, kind = [data[k] for k in ('features','target','length','signer','kind')]
        folds, keep = oof['folds'],oof['keep']
        base = data['base']
        pred = {key:oof[key] for key in ('adaptive','ridge','mlp','tcn')}
        def key(z,i):
            return tuple(z[k][i] for k in ('uid','kind','start','side','length'))
        lookup = {key(data,i):i for i in range(len(x))}
    path = OUT/'loss-v2'
    with np.load(path/'synthetic.npz') as a, np.load(path/'damaged.npz') as b:
        order = np.array([lookup[key(z,i)] for z in (a,b) for i in range(len(z['uid']))])
        assert np.array_equal(np.sort(order),np.arange(len(x)))
        features = np.concatenate([a['x'],b['x']])[np.argsort(order)]
        assert np.allclose(features,x[:,0,1:13])
    r2 = np.load(path/'predictions.npz')['random_model'][np.argsort(order)]
    valid = np.arange(3)<n[:,None]
    residual = (y-base).reshape(len(x),3,63)
    rr = np.full(len(x),np.nan)
    for fold in range(5):
        tr = np.flatnonzero(keep & (folds!=fold))
        te = np.flatnonzero(folds==fold)
        assert not set(signer[tr]) & set(signer[te])
        failed = np.full(len(x),-1)
        for aa,bb in GroupKFold(4).split(tr,groups=signer[tr]):
            a,b = tr[aa],tr[bb]
            obs = x[a][valid[a]]
            mean,std = obs.mean(0),obs.std(0).clip(1e-6)
            model = Ridge(alpha=1000).fit(np.clip((obs-mean)/std,-6,6),residual[a][valid[a]])
            q = model.predict(np.clip((x[b].reshape(-1,x.shape[2])-mean)/std,-6,6))
            diff = (q.reshape(base[b].shape)+base[b]-y[b])*valid[b,...,None,None]
            failed[b] = np.linalg.norm(diff,axis=-1).mean(-1).max(1)>10
        assert (failed[tr]>=0).all()
        rr[te] = fit(features[tr],failed[tr]).predict_proba(features[te])[:,1]
    assert np.isfinite(rr).all()
    report = {}
    for group in ('video','model','random'):
        ix = kind==group
        result = report[group] = {}
        for gate,score in [('R2',r2),('ridge_risk',rr)]:
            sel = ix & (score<=.1)
            for name,p in pred.items():
                if gate!='R2' and name!='ridge':
                    continue
                e = np.linalg.norm(p-y,axis=-1).mean(-1)
                bad = e.max(1)>10
                result[gate+'_'+name] = dict(total=int(ix.sum()),accepted=int(sel.sum()),
                    failed=int(bad[sel].sum()),rate=float(bad[sel].mean()),
                    mpjpe=float((e.sum(1)/n)[sel].mean()),
                    brier=float(np.mean((bad[ix]-score[ix])**2)))
        print(group,result,flush=True)
    np.savez(ROOT/'gate.npz',r2=r2,ridge_risk=rr)
    (ROOT/'gate.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    run()
