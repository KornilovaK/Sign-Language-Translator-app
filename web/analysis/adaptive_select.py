"""One method per gap. Labels for neural candidates use nested signer splits."""
import numpy as np
from catboost import CatBoostRegressor
from analysis.adaptive_data import DEST, ROOT, METHODS
from analysis.adaptive_inner import partition
from analysis.sequence_eval import SEED, classic


def features(a,w,r):
    # Only observed hand endpoints, outer neighbours, and Pose (including the gap).
    n=len(a)
    centre=a.shape[1]//2
    left,right=centre-r,centre+r
    norm=lambda x:np.linalg.norm(x,axis=-1)
    l,b=a[:,left],a[:,right]
    offset=w[:,left:right+1]
    guide=classic('PoseDelta',a,w,r)
    linear=classic('Linear',a,w,r)
    smooth=classic('Kalman',a,w,r)
    cubic=classic('Spline',a,w,r)
    def mean(x):
        return norm(x).reshape(n,-1).mean(1)
    f=[mean(b-l),mean(b[:,:1]-l[:,:1]),mean((b-b[:,:1])-(l-l[:,:1])),
       mean(l[:,0]-w[:,left]),mean(b[:,0]-w[:,right]),mean(guide-linear),
       mean(smooth-linear),mean(smooth-guide),mean(smooth-cubic),mean(cubic-guide),
       mean(np.diff(offset,axis=1)),mean(np.diff(offset,n=2,axis=1)),
       norm(np.diff(offset,axis=1)).max(1),mean(np.diff(guide,axis=2)),
       mean(l-l[:,:1]),mean(b-b[:,:1])]
    for edge,step in ((left,-1),(right,1)):
        prev=a[:,np.clip(edge+step,0,a.shape[1]-1)]
        f.extend([mean(prev-a[:,edge]),mean((prev-a[:,edge])*step-(b-l)/(2*r))])
    f=np.stack(f,1).reshape(-1,2,len(f))
    wrists=offset.reshape(-1,2,2*r+1,2)
    pair=norm(wrists[:,0]-wrists[:,1])
    context=np.column_stack([np.full(n//2,2*r-1),pair.min(1),pair.max(1)])
    return np.stack([np.column_stack([f[:,0],f[:,0],context,np.zeros(n//2)]),
                     np.column_stack([f[:,1],f[:,1],context,np.zeros(n//2)]),
                     np.column_stack([f.min(1),f.max(1),context,np.ones(n//2)])],1)


def targets(fold,groups,y):
    train=groups!=fold
    inner=np.full_like(y[..., -3:],np.nan)
    p,q=partition(fold)
    for fit,hold in ((p,q),(q,p)):
        assert fold not in fit+hold and set(fit).isdisjoint(hold)
        select=np.isin(groups,hold)
        for j,kind in enumerate(METHODS[-3:]):
            v=np.load(DEST/f'{kind}-{fit[0]}{fit[1]}.npy')
            assert np.isnan(v[np.isin(groups,fit)]).all()
            inner[select,...,j]=v[select]
    t=np.concatenate([y[train,...,:-3],inner[train]],axis=-1)
    assert np.isfinite(t).all()
    return t


def model():
    return CatBoostRegressor(loss_function='MultiRMSE',iterations=150,depth=5,
        learning_rate=.08,random_seed=SEED,thread_count=3,verbose=False,allow_writing_files=False)


def fit(m,x,y):
    # Regress excess error relative to the candidate mean; centering removes common difficulty.
    m.fit(x.reshape(-1,x.shape[-1]),(y-y.mean(-1,keepdims=True)).reshape(-1,len(METHODS)))


def run():
    z=dict(np.load(ROOT/'windows.npz'))
    a=z['hands'].transpose(0,2,1,3,4).reshape(-1,11,21,2)
    w=z['wrists'].transpose(0,2,1,3).reshape(-1,11,2)
    x=np.stack([features(a,w,r) for r in range(1,6)],1).astype('f')
    y=np.stack([np.nanmean(np.load(ROOT/f'{k}-errors.npy'),3) for k in METHODS],-1)
    scores=np.full_like(y,np.nan)
    for fold in range(5):
        test=z['fold']==fold
        m=model()
        fit(m,x[~test],targets(fold,z['fold'],y))
        scores[test]=m.predict(x[test].reshape(-1,x.shape[-1])).reshape(y[test].shape)
        print('fold',fold,flush=True)
    assert np.isfinite(scores).all()
    np.save(DEST/'scores.npy',scores)
    m=model()
    fit(m,x,y)
    m.save_model(str(DEST/'selector.cbm'))


if __name__=='__main__':
    run()
