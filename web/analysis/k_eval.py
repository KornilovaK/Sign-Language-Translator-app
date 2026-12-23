"""Evaluate frozen K methods and a downstream validation-only recognition probe."""
import json
import time
import numpy as np
import torch
from sklearn.metrics import f1_score
from analysis.kinematic import Inference,K,CACHE,ROOT,anchors,rotation,bones,norm
from analysis.recovery_strata import V,R,ci


def metrics(p,y,n):
    mask=np.arange(p.shape[1])<n[:,None]
    def avg(x):
        return (x*mask).sum(1)/n
    def angles(v):
        b=bones(v).reshape(len(v),v.shape[1],5,4,3)
        unit=b/norm(b).clip(1e-8)[...,None]
        return np.degrees(np.arccos((unit[:,:,:,:-1]*unit[:,:,:,1:]).sum(-1).clip(-1,1)))
    e=norm(p-y)
    m=e.mean(2)*mask
    rot=rotation(p[mask],y[mask])
    theta=np.zeros_like(m)
    theta[mask]=np.degrees(np.arccos(((np.trace(rot,axis1=1,axis2=2)-1)/2).clip(-1,1)))
    # Endpoint errors are zero, so second differences give acceleration error.
    acc=np.diff(np.pad((p-y)*mask[:,:,None,None],((0,0),(1,1),(0,0),(0,0))),n=2,axis=1)
    return np.column_stack([avg(m),avg(e[:,:,4::4].mean(2)),
        avg(abs(angles(p)-angles(y)).mean((2,3))),avg(theta),
        avg(abs(norm(bones(p))-norm(bones(y))).mean(2)),avg(norm(acc).mean(2)),100*(m.max(1)>10)])


def probe(model):
    z=dict(np.load(K/'probe.npz'))
    y,v=z['y'],z['val']
    def encode(a):
        x=(a/z['counts'].clip(1)[:,:,None,None,None]).reshape(len(a),-1)
        return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-9)
    x=encode(z['sums'])
    centers=np.zeros((999,x.shape[1]))
    np.add.at(centers,y[~v],x[~v])
    centers/=norm(centers).clip(1e-9)[:,None]
    baseline=(x[v]@centers.T).argmax(1)
    affected=np.isin(np.flatnonzero(v),z['clip'])
    results={}
    for k in range(-1,8):
        a=z['sums'].copy()
        if k>=0:
            p=model(k,z['features'],z['base'])
            if k==7:
                p,risk,_=p
                p=p*(risk<=.1)[:,None,None,None]
            for j in range(3):
                ix=z['length']>j
                np.add.at(a,(z['clip'][ix],z['bins'][ix,j],z['side'][ix]),p[ix,j])
        pred=(encode(a)[v]@centers.T).argmax(1)
        t=y[v]
        results[str(k)]=dict(macro_f1=100*f1_score(t,pred,labels=np.arange(999),average='macro',zero_division=0),
            changed=int((pred!=baseline).sum()),correct=int((pred[affected]==t[affected]).sum()),
            affected=int(affected.sum()),top1=100*np.mean(pred==t))
    return results


def run():
    torch.set_num_threads(1)
    models=[Inference(i) for i in range(5)]
    items=[dict(np.load(V/f'{tag}.npz')) for tag in ['expanded','rare']]
    d={k:np.concatenate([a[k] for a in items]) for k in items[0]}
    x,b,n,y=d['features'],d['base'],d['length'],d['target']
    folds=np.concatenate([np.load(R/f'{tag}.npz')['folds'] for tag in ['expanded','rare']])
    train=np.load(CACHE)
    assert set(train['uid']).isdisjoint(d['uid'])
    ref=np.load(ROOT/'oof.npz')['folds']
    preds=np.empty((7,*b.shape),dtype='f')
    risk=np.empty(len(n))
    use=np.empty(len(n),bool)
    for i,model in enumerate(models):
        ix=folds==i
        assert set(train['signer'][ref!=i]).isdisjoint(d['signer'][ix])
        for k in range(7):
            preds[k,ix]=model(k,x[ix],b[ix])
        q,risk[ix],use[ix]=model(7,x[ix],b[ix])
        np.testing.assert_allclose(q,preds[6,ix])
    referr=np.concatenate([np.load(R/f'{tag}.npz')['err_blend'] for tag in ['expanded','rare']])
    np.testing.assert_allclose(norm(preds[1]-y).mean(2)*(x[:,:,0]>0),referr,atol=.001)
    values=np.stack([metrics(p,y,n) for p in preds])
    assert np.isfinite(values).all()
    accepted=risk<=.1
    np.savez(K/'results.npz',values=values,risk=risk,use4=use,uid=d['uid'],signer=d['signer'],length=n)
    result=dict(columns=['mpjpe','tips','joint_deg','palm_deg','bone','acceleration','bad_pct'],
        intervals=len(n),accepted=int(accepted.sum()),coverage=float(accepted.mean()),use4=float(use.mean()),
        full=values.mean(1).tolist(),common=values[:,accepted].mean(1).tolist(),
        delta_vs_k1=ci(d['signer'],(values[:,:,0]-values[1,:,0]).T),
        by_length={str(j):values[:,n==j].mean(1).tolist() for j in (1,2,3)},
        macro=probe(models[0]))
    times=np.zeros((200,8))
    rng=np.random.default_rng(99)
    for i,j in enumerate(rng.choice(len(x),220)):
        args=x[j:j+1],b[j:j+1]
        for k in rng.permutation(8):
            start=time.perf_counter_ns()
            models[0](int(k),*args)
            if i>=20:
                times[i-20,k]=(time.perf_counter_ns()-start)/1e6
    result['cpu_ms_p50_p95']=np.percentile(times,[50,95],axis=0).T.tolist()
    (K/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
