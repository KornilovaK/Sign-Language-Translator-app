"""Paired signer bootstrap of fixed, cross-fitted and hindsight gap choices."""
import json
import numpy as np
from analysis.adaptive_data import DEST,ROOT,METHODS,SIZES
from analysis.sequence_eval import SEED,LIMIT


def bootstrap(signers):
    ids,g=np.unique(signers,return_inverse=True)
    n=len(ids)
    weights=np.vstack([np.ones(n),np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,2000)])
    denom=weights@np.bincount(g)
    def ci(v):
        means=weights@np.bincount(g,weights=v.reshape(len(g),-1).mean(1))/denom
        return [float(means[0]),*np.percentile(means[1:],[2.5,97.5]).tolist()]
    return ci


def pick(a,index):
    return np.take_along_axis(a,index[...,None],-1)[...,0]


def report():
    signers=np.load(ROOT/'windows.npz')['signer']
    ci=bootstrap(signers)
    e=np.stack([np.load(ROOT/f'{k}-errors.npy') for k in METHODS],-1)
    m=np.nanmean(e,3)
    p=np.nanmax(e,3)
    scores=np.load(DEST/'scores.npy')
    policy=scores.argmin(-1)
    choices={k:np.full(m.shape[:-1],i) for i,k in enumerate(METHODS)}
    choices.update(Oracle=m.argmin(-1),CatBoost=policy,OracleSuccess=p.argmin(-1))
    choices['NoNeuralAtInference']=scores[...,:7].argmin(-1)
    eight=[0,1,2,3,4,7,8,9]
    choices['Oracle8']=np.array(eight)[m[...,eight].argmin(-1)]
    choices['LengthRule']=np.broadcast_to(np.array([3,3,3,7,7])[None,:,None],policy.shape)
    results={}
    for name,idx in choices.items():
        err=pick(m,idx)
        success=pick(p,idx)<LIMIT
        results[name]=dict(error=ci(err),success=ci(success),counts=dict(zip(METHODS,np.bincount(
            idx.ravel(),minlength=len(METHODS)).tolist())),by_gap=err.mean((0,2)).tolist(),
            by_gap_success=success.mean((0,2)).tolist(),
            delta={k:ci(err-pick(m,choices[k])) for k in ('BiGRU','Kalman','LengthRule')},
            success_delta={k:ci(success.astype(float)-(pick(p,choices[k])<LIMIT)) for k in ('BiGRU','Kalman')})
    common=np.load(DEST/'context-41.npz')['keep']
    context={}
    for s in SIZES:
        if s==11:
            keep=np.ones(len(m),bool)
            mean,peak=m,p
        else:
            z=np.load(DEST/f'context-{s}.npz')
            keep,mean,peak=z['keep'],z['mean'],z['peak']
        data={}
        for key,sel in [('common',common[keep]),('available',np.ones(len(mean),bool))]:
            group=signers[keep][sel]
            sub=bootstrap(group)
            data[key]=dict(clips=len(group),signers=len(set(group)))
            for i,name in enumerate(METHODS):
                y=mean[sel,...,i]
                data[key][name]=dict(error=sub(y),success=sub(peak[sel,...,i]<LIMIT),
                     delta11=sub(y-m[keep][sel,...,i]),before=sub(m[keep][sel,...,i]),
                     by_gap=y.mean((0,2)).tolist())
        context[s]=data
    combined=dict(policies=results,context=context)
    (DEST/'report.json').write_text(json.dumps(combined,indent=2,allow_nan=False))
    for k in ('BiGRU','Kalman','Oracle8','Oracle','OracleSuccess','CatBoost','LengthRule'):
        print(k,results[k]['error'],results[k]['success'])
    print(results['CatBoost'])
    print(context[21]['available']['Kalman'])


if __name__=='__main__':
    report()
