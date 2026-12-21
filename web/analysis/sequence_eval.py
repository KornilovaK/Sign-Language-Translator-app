"""Evaluate all masked frames, keeping Pose-assigned hand identities fixed."""
import json
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from analysis.sequence_data import ROOT, PARENT, LENGTHS, OUT
from analysis.gap_study import SEED, LIMIT

METHODS=('Linear','Spline','PCHIP','Kalman','Kinematic','Pose','PoseDelta','BiGRU','TCN','Graph')


def kalman_weights(known, query):
    # Constant velocity state with white acceleration. Gaussian conditioning
    # yields the smoothed position mean given observations on both sides.
    F=np.array([[1.,1.],[0.,1.]])
    Q=np.array([[1/3,.5],[.5,1.]])
    size=len(known)+len(query)
    cov=np.zeros((size,size,2,2))
    cov[0,0]=np.eye(2)*1e5
    for i in range(1,size):
        cov[i,:i]=F@cov[i-1,:i]
        cov[:i,i]=cov[i,:i].transpose(0,2,1)
        cov[i,i]=F@cov[i-1,i-1]@F.T+Q
    c=cov[:,:,0,0]
    k=c[np.ix_(query,known)]@np.linalg.inv(c[np.ix_(known,known)]+np.eye(len(known))*.1)
    return k.astype('f')


def classic(name,h,w,r):
    c=h.shape[1]//2
    t=np.arange(c+1-r,c+r)
    known=np.setdiff1d(np.arange(h.shape[1]),t)
    a,b=h[:,c-r],h[:,c+r]
    u=((t-c+r)/(2*r)).astype('f')[None,:,None,None]
    x=a[:,None]*(1-u)+b[:,None]*u
    if name=='Linear':
        return x
    if name=='PoseDelta':
        line=w[:,c-r,None]*(1-u[...,0])+w[:,c+r,None]*u[...,0]
        return x+(w[:,t]-line)[:,:,None]
    if name=='Pose':
        return x+(w[:,t,None]-x[:,:,:1])
    if name=='Kalman':
        return np.einsum('ij,bjkd->bikd',kalman_weights(known,t),h[:,known])
    if name in ('Spline','PCHIP'):
        if len(known)==2:
            return x
        fn=CubicSpline if name=='Spline' else PchipInterpolator
        return fn(known,h[:,known],axis=1)(t).astype('f')
    if name!='Kinematic':
        raise ValueError(name)
    # Interpolate projected bone lengths and their shortest angular arcs.
    def polar(p):
        d=p[:,1:]-p[:,PARENT]
        return np.linalg.norm(d,axis=-1)[:,None],np.arctan2(d[:,:,1],d[:,:,0])[:,None]
    la,ta=polar(a)
    lb,tb=polar(b)
    angle=ta+u[...,0]*((tb-ta+np.pi)%(2*np.pi)-np.pi)
    bone=(la[...,None]*(1-u)+lb[...,None]*u)*np.stack([np.cos(angle),np.sin(angle)],-1)
    for i,parent in enumerate(PARENT):
        x[:,:,i+1]=x[:,:,parent]+bone[:,:,i]
    return x


def evaluate(name,h,w):
    n=len(h)//2
    net=np.load(ROOT/f'{name}.npy',mmap_mode='r') if name in METHODS[-3:] else None
    errors=np.full((n,5,3,9),np.nan,dtype='f')
    for j,length in enumerate(LENGTHS):
        r=j+1
        span=slice(6-r,5+r)
        for i in range(0,len(h),512):
            s=slice(i,i+512)
            pred=classic(name,h[s],w[s],r) if net is None else net[s,j,span]
            truth=h[s,span]
            assert np.isfinite(pred).all()
            err=np.linalg.norm(pred-truth,axis=-1).mean(-1).reshape(-1,2,length)
            errors[i//2:i//2+len(err),j,:,:length]=np.concatenate([err,err.max(1,keepdims=True)],1)
    assert np.isfinite(errors).sum() == n*3*sum(LENGTHS)
    np.save(ROOT/f'{name}-errors.npy',errors)
    return errors


def summarize():
    z=np.load(ROOT/'windows.npz')
    people,group=np.unique(z['signer'],return_inverse=True)
    n=len(people)
    boot=np.vstack([np.ones(n),np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,2000)])
    denom=boot@np.bincount(group)
    def dist(values):
        return (boot@np.bincount(group,weights=values))/denom
    def ci(x):
        return [float(x[0]),*np.percentile(x[1:],[2.5,97.5]).tolist()]
    results={}
    risks={}
    successes={}
    for name in METHODS:
        e=np.load(ROOT/f'{name}-errors.npy')
        ok=np.nanmax(e,axis=3)<LIMIT
        mean=np.nanmean(e,axis=3)
        risks[name]=dist(mean.mean((1,2)))
        successes[name]=dist(ok.mean((1,2)))
        result=dict(error=ci(risks[name]),all_good=ci(dist(ok.mean((1,2)))),
                    frame_error=ci(dist(np.nanmean(e,(1,2,3)))),
                    worst=ci(dist(np.nanmax(e,axis=3).mean((1,2)))),
                    equal_signer=float((np.bincount(group,weights=mean.mean((1,2)))/np.bincount(group)).mean()))
        for mode,sl in [('one',slice(0,2)),('both',slice(2,3))]:
            result[mode]={str(l):dict(error=ci(dist(mean[:,j,sl].mean(1))),
                            all_good=ci(dist(ok[:,j,sl].mean(1))),
                            profile=e[:,j,sl,:l].mean((0,1)).tolist()) for j,l in enumerate(LENGTHS)}
        results[name]=result
        print(name,*(np.round(result[k],5) for k in ('error','all_good','frame_error')),flush=True)
    for name in METHODS:
        results[name]['delta']={ref:ci(risks[name]-risks[ref]) for ref in METHODS}
        results[name]['success_delta']={ref:ci(successes[name]-successes[ref]) for ref in METHODS}
    (ROOT/'report.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    import sys
    z=np.load(ROOT/'windows.npz')
    h=z['hands'].transpose(0,2,1,3,4).reshape(-1,11,21,2)
    w=z['wrists'].transpose(0,2,1,3).reshape(-1,11,2)
    for method in sys.argv[1:] or METHODS:
        evaluate(method,h,w)
        print(method,flush=True)
    if all((ROOT/f'{k}-errors.npy').exists() for k in METHODS):
        summarize()
