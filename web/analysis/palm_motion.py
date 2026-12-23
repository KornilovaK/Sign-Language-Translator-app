"""Separate palm rotation from finger motion on observed recovery anchors."""
import json
import sys
import numpy as np
from analysis.recovery_strata import R,V,ci


def decompose(a,b):
    palm = [0,5,9,13,17]
    def center(x):
        return x-x[:,palm].mean(1,keepdims=True)
    a,b = center(a),center(b)
    u,_,vt = np.linalg.svd(a[:,palm].transpose(0,2,1)@b[:,palm])
    u[:,:,-1] *= np.sign(np.linalg.det(u@vt))[:,None]
    rot = u@vt
    np.testing.assert_allclose(np.linalg.det(rot),1,atol=1e-5)
    aligned = a@rot
    def angle(c):
        return np.degrees(np.arccos(np.clip(c,-1,1)))
    turn = angle((np.trace(rot,axis1=1,axis2=2)-1)/2)
    # Three phalangeal directions per digit, relative to the rotated palm.
    def bones(x):
        v = np.diff(x[:,1:].reshape(-1,5,4,3),axis=2)
        return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
    fingers = angle((bones(aligned)*bones(b)).sum(-1)).mean((1,2))
    residual = np.linalg.norm((aligned-b)[:,[4,8,12,16,20]],axis=-1).mean(1)
    return turn,fingers,residual


def load(tag, balanced=True):
    d = dict(np.load(V/f'{tag}.npz'))
    p = dict(np.load(R/f'{tag}.npz'))
    x = d['features'][:,0].astype(float)
    a,b = x[:,13:139].reshape(-1,2,21,3).transpose(1,0,2,3)
    np.testing.assert_allclose(np.linalg.norm(a-b,axis=-1).mean(1),x[:,2],atol=.001)
    np.testing.assert_allclose(np.linalg.norm(d['base']-d['target'],axis=-1).mean(-1),p['err_adaptive'],atol=.001)
    turn,fingers,tips = decompose(a,b)
    cols = {k:d[k] for k in ('uid','signer','mode','start','length','side')}
    cols.update(turn=turn,fingers=fingers,tips=tips,speed=x[:,3],span=x[:,5],
                error=p['err_blend'].sum(1)/d['length'])
    if tag!='rare' and balanced:
        z = dict(np.load(R/f'{tag}_balanced.npz'))
        def keys(t):
            return zip(t['uid'],t['start'],t['side'],t['length'])
        index = dict(zip(keys(d),range(len(a))))
        ix = [index[k] for k in keys(z)]
        cols = {k:v[ix] for k,v in cols.items()}
        np.testing.assert_allclose(cols['error'],z['blend'])
        cols.update({k:z[k] for k in ('light','contrast','sharpness','speed')})
    return cols


def analyze(d,second='fingers'):
    s,y = d['signer'],d['error']
    ids = np.unique(s)
    fields = ['turn',second,'speed','span']+[k for k in ('light','contrast','sharpness') if k in d]
    z = np.column_stack([d[k] for k in fields])
    z = (z-z.mean(0))/z.std(0)
    def dummy(k):
        return (d[k][:,None]==np.unique(d[k])[1:]).astype(float)
    X = np.column_stack([z,np.ones(len(y)),dummy('signer'),dummy('mode'),dummy('length')])
    def fit(mask):
        x,t = X[mask],y[mask]
        def model(q):
            b = np.linalg.lstsq(q,t,rcond=None)[0]
            return b,np.sum((t-q@b)**2)
        coef,rss = model(x)
        return np.r_[coef[:2],[1-rss/model(np.delete(x,i,axis=1))[1] for i in (0,1)]]
    loo = np.array([fit(s!=k) for k in ids])
    result = dict(n=len(y),ids=len(ids),clips=len(set(d['uid'])),corr=np.corrcoef(z[:,:2].T)[0,1],
                  coefficients_and_partial_r2=fit(np.ones(len(y),bool)).tolist(),
                  leave_min=loo.min(0).tolist(),leave_max=loo.max(0).tolist())
    for k in fields[:2]:
        groups = [np.array_split(ix[np.argsort(d[k][ix])],3) for ix in
                  [np.flatnonzero(s==v) for v in ids] if len(ix)>=3]
        if len(groups)<2:
            continue
        means = np.array([[y[g].mean() for g in row] for row in groups])
        result[k] = dict(ids=len(groups),thirds=means.mean(0).tolist(),
            median=[float(np.median(d[k][np.concatenate(gs)])) for gs in zip(*groups)],
            delta=ci(np.arange(len(groups)),(means[:,2]-means[:,0])[:,None])[0])
    return result


def paired_effect(d):
    # Equal signer weights, equal clip weights within signer. Absorb signer intercepts.
    s,y = d['signer'],d['error']
    ids = np.unique(s)
    fields = ['turn','fingers','speed','span']+[k for k in ('light','contrast','sharpness') if k in d]
    x = np.column_stack([d[k] for k in fields])
    weights = np.zeros(len(s))
    for t in ids:
        _,ix,n = np.unique(d['uid'][s==t],return_inverse=True,return_counts=True)
        weights[s==t] = 1/(len(ids)*len(n)*n[ix])
    x = x-weights@x
    x /= np.sqrt(weights@(x*x))
    def dummy(k):
        return (d[k][:,None]==np.unique(d[k])[1:]).astype(float)
    a = np.column_stack([x,dummy('mode'),dummy('length'),y])
    blocks = []
    for t in ids:
        w,b = weights[s==t],a[s==t]
        b = b-(w@b)/w.sum()
        blocks.append((b.T*w)@b)
    blocks = np.stack(blocks)
    def fit(mat):
        return (np.linalg.pinv(mat[...,:-1,:-1],hermitian=True)@mat[...,:-1,-1:])[...,:2,0]
    rng = np.random.default_rng(764)
    draws = rng.multinomial(len(ids),np.ones(len(ids))/len(ids),10000)
    out = np.vstack([fit(np.einsum('ij,jkl->ikl',part,blocks)) for part in np.array_split(draws,40)])
    def contrast(b):
        return np.stack([b[...,0],b[...,1],b[...,0]-b[...,1]],axis=-1)
    return dict(ids=len(ids),clips=len(set(d['uid'])),intervals=len(s),
                rotation_fingers_difference=np.column_stack([contrast(fit(blocks.sum(0))),
                    np.percentile(contrast(out),[2.5,97.5],axis=0).T]).tolist())


def extended(tag):
    data = [load(tag,False)]
    if (R/'rare.npz').exists():
        data.append(load('rare',False))
    joined = {k:np.concatenate([d[k] for d in data]) for k in data[0]}
    counts = {t:len(set(joined['uid'][joined['signer']==t])) for t in np.unique(joined['signer'])}
    include = np.array([counts[t]>=3 for t in joined['signer']])
    selected = {k:v[include] for k,v in joined.items()}
    res = dict(clips_per_id=counts,weighted=paired_effect(selected))
    res["rare_included"] = len(data)>1
    for key,mask in {"no_extremes":(selected["turn"]<90)&(selected["fingers"]<60),
                     "min10":np.array([counts[t]>=10 for t in selected["signer"]]),
                     "min40":np.array([counts[t]>=40 for t in selected["signer"]])}.items():
        res[key] = paired_effect({k:v[mask] for k,v in selected.items()})
    res["tips"] = paired_effect(dict(selected,fingers=selected["tips"]))
    (R/f'{tag}_extended.json').write_text(json.dumps(res,indent=2))
    np.savez(R/f'{tag}_extended.npz',**selected)
    print(res['weighted'])


def run(tag):
    d = load(tag)
    np.savez(R/f'{tag}_palm.npz',**d)
    report = {k:analyze(d,k) for k in ["fingers","tips"]} if tag!="rare" else dict(ids=len(set(d["signer"])),clips=len(set(d["uid"])))
    if tag!="rare":
        report["paired"] = paired_effect(d)
        extended(tag)
    (R/f'{tag}_palm.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=='__main__':
    run(sys.argv[1])
