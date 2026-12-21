"""Cross-fitted classical selector and method-specific failure estimates."""
import numpy as np
from catboost import CatBoostRegressor, CatBoostClassifier
from analysis.adaptive_data import DEST, ROOT, METHODS
from analysis.adaptive_select import features
from analysis.sequence_eval import SEED, LIMIT

NAMES=METHODS[:7]
OUT=DEST/'classical'
THRESHOLDS=(.01,.025,.05,.10,.15,.20,.30,.50,1.)


def make_data(size):
    z=dict(np.load(ROOT/'windows.npz'))
    if size==11:
        keep=np.ones(len(z['fold']),bool)
        h,w=z['hands'],z['wrists']
        e=np.stack([np.load(ROOT/f'{k}-errors.npy') for k in NAMES],-1)
        mean,peak=np.nanmean(e,3),np.nanmax(e,3)
    elif size==21:
        ext=dict(np.load(DEST/'context-21.npz'))
        keep=ext['keep']
        c=np.load(DEST/'context.npz')
        h,w=c['hands'][keep,10:31],c['wrists'][keep,10:31]
        mean,peak=ext['mean'][...,:7],ext['peak'][...,:7]
    else:
        raise ValueError(size)
    h=h.transpose(0,2,1,3,4).reshape(-1,size,21,2)
    w=w.transpose(0,2,1,3).reshape(-1,size,2)
    x=np.stack([np.concatenate([features(h[i:i+512],w[i:i+512],r)
                for i in range(0,len(h),512)]) for r in range(1,6)],1).astype('f')
    assert np.isfinite(x).all() and np.isfinite(mean).all() and np.isfinite(peak).all()
    return dict(x=x.reshape(-1,44),mean=mean.reshape(-1,7),peak=peak.reshape(-1,7),
                fold=z['fold'][keep].repeat(15),keep=keep)


def fit(x,y,bad):
    opts=dict(iterations=110,depth=5,learning_rate=.09,random_seed=SEED,
              thread_count=3,verbose=False,allow_writing_files=False)
    selector=CatBoostRegressor(loss_function='MultiRMSE',**opts)
    selector.fit(x,y-y.mean(1,keepdims=True))
    risk=CatBoostClassifier(loss_function='MultiLogloss',**opts)
    risk.fit(x,bad.astype(int))
    return selector,risk


def decide(selector,risk,x,threshold):
    if not 0<=threshold<=1:
        raise ValueError('risk threshold outside [0,1]')
    choice=selector.predict(x).argmin(1)
    failure=risk.predict_proba(x)[np.arange(len(x)),choice]
    return choice,failure,failure<=threshold


def recover(selector,risk,h,w,r,mode,threshold=.05):
    """h=(2,T,21,2), w=(2,T,2), shoulder units. Return None on rejection."""
    from analysis.sequence_eval import classic
    if mode not in (0,1,2) or r not in range(1,6) or h.shape[1] not in (11,21):
        raise ValueError('mode 0/1/both=2, radius 1..5, context 11/21')
    x=features(h,w,r)[:,mode]
    if not np.isfinite(x).all():
        return None,None,None
    sel,fail,accept=decide(selector,risk,x,threshold)
    k=NAMES[sel[0]]
    if not accept[0]:
        return None,k,float(fail[0])
    result=classic(k,h,w,r)
    return (result if mode==2 else result[mode:mode+1]),k,float(fail[0])


def run(size):
    OUT.mkdir(exist_ok=True)
    d=make_data(size)
    x,y,peak,g=(d[k] for k in ('x','mean','peak','fold'))
    choice=np.full(len(g),-1)
    failure=np.full(len(g),np.nan)
    for f in range(5):
        a=g!=f
        b=~a
        s,q=fit(x[a],y[a],peak[a]>=LIMIT)
        choice[b],failure[b],_=decide(s,q,x[b],1)
        print(size,f,b.sum(),flush=True)
    assert np.isfinite(failure).all() and (choice>=0).all()
    np.savez(OUT/f'oof-{size}.npz',choice=choice,risk=failure,mean=y,peak=peak,keep=d['keep'])
    s,q=fit(x,y,peak>=LIMIT)
    s.save_model(str(OUT/f'selector-{size}.cbm'))
    q.save_model(str(OUT/f'risk-{size}.cbm'))


class ClassicalRecovery:
    """Offline gate for one centred odd gap. Inputs are already shoulder-normalized."""
    def __init__(self, folder=OUT):
        self.models={}
        for size in (11,21):
            self.models[size]=(
                CatBoostRegressor().load_model(str(folder/f'selector-{size}.cbm')),
                CatBoostClassifier().load_model(str(folder/f'risk-{size}.cbm')))

    def apply(self,h,w,seen,length,mode,threshold=.05):
        """Return a copy; preserve the original mask and identify imputed points separately."""
        h,w,seen=np.asarray(h),np.asarray(w),np.asarray(seen,bool)
        if (len(h.shape)!=4 or h.shape[0]!=2 or h.shape[2:]!=(21,2)
            or h.shape[1] not in (11,21) or w.shape!=h.shape[:2]+(2,)
            or seen.shape!=h.shape[:2] or length not in (1,3,5,7,9)
            or mode not in (0,1,2) or not 0<=threshold<=1):
            raise ValueError('invalid recovery inputs')
        mid=h.shape[1]//2
        r=length//2+1
        span=slice(mid-r+1,mid+r)
        hands=slice(0,2) if mode==2 else slice(mode,mode+1)
        missing=np.zeros_like(seen)
        missing[hands,span]=True
        if seen[missing].any():
            raise ValueError('would overwrite an observed hand')
        result=dict(points=h.copy(),imputed=np.zeros_like(seen),accepted=False,
                    method=None,risk=None,window=None)
        for size in (21,11):
            if h.shape[1]<size:
                continue
            sel=slice(mid-size//2,mid+size//2+1)
            required=~missing[:,sel]
            a=h[:,sel].copy()
            if not (seen[:,sel][required].all() and np.isfinite(a[required]).all()
                    and np.isfinite(w[:,sel]).all()):
                continue
            a[~required]=0
            pred,method,risk=recover(*self.models[size],a,w[:,sel],r,mode,threshold)
            result.update(method=method,risk=risk,window=size)
            if pred is not None and np.isfinite(pred).all():
                result['points'][hands,span]=pred
                result.update(imputed=missing,accepted=True)
            break
        return result


if __name__=='__main__':
    for length in (21,11):
        run(length)
