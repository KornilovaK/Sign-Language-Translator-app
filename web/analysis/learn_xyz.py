"""Learn residual world coordinates on masked train clips only."""
from collections import defaultdict
import numpy as np
from analysis.world_controls import DATA, OUT, predict, fuse

ROOT = OUT/'learn-xyz-v1'
CACHE = ROOT/'controls.npz'


def interval(a,trial,l,s,n,aspect,pose,expected=None,*,max_gap=3):
    b = l+n
    left,right = trial['world_xyz'][[l-1,b],s]
    img = trial['image_xyz'][l-1:b+1,s]
    f,preds = predict(left,right,img,aspect,pose[l-1:b+1],s,max_gap=max_gap)
    base = preds[int(f[1]>=15)]*1000
    target = a['world_xyz'][l:b,s]*1000
    if expected is not None:
        assert abs(np.linalg.norm(base-target,axis=-1).mean()-expected)<.001
    t = np.arange(1,n+1)[:,None,None]/(n+1)
    linear = ((1-t)*left+t*right)*1000
    local = (img-img[:,:1])*[aspect,1,aspect]
    delta = local[1:-1]-(1-t)*local[0]-t*local[-1]
    feat = np.column_stack([t.ravel(),np.tile(np.r_[f,left.ravel()*1000,right.ravel()*1000],(n,1)),
                            (base-linear).reshape(n,-1),delta.reshape(n,-1)])
    def pad(arr):
        return np.pad(arr.astype('f'),[(0,max_gap-n)]+[(0,0)]*(arr.ndim-1))
    return pad(feat),pad(base),pad(target)


def prepare():
    ROOT.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for file in ('synthetic','damaged'):
        with np.load(OUT/'loss-v2'/f'{file}.npz') as z:
            for uid, signer, kind, l, s, n, e in zip(*(z[k] for k in
                    ('uid','signer','kind','start','side','length','e'))):
                groups[uid].append((signer,kind,l,s,n,e[-1,0]))
    records = []
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids,off,p,m,w,h,x,y = [z[k] for k in ('video_id','offsets','pose','masks','width','height','h0','h1')]
        for i,uid in enumerate(ids.tolist()):
            if uid not in groups:
                continue
            sl = slice(*off[i:i+2])
            pose,mask = p[sl],m[sl].astype(bool)
            aspect = w[i]/h[i]
            old = np.stack((x[sl],y[sl]),1)
            with np.load(OUT/'clips'/f'{uid}.npz') as z:
                im,world,seen = z['image_xyz'],z['world_xyz'],z['present']
            def apply(v):
                return fuse(old,mask[:,:2],np.where(v[...,None,None],im,0),
                            np.where(v[...,None,None],world,0),v,pose,mask[:,2],aspect)
            a = apply(seen)
            for signer,kind,l,s,n,expected in groups.pop(uid):
                b = l+n
                v = seen.copy()
                v[np.arange(l,b),a['new_index'][l:b,s]] = False
                trial = apply(v)
                assert (trial['source'][l:b,s]==2).all()
                feat,base,target = interval(a,trial,l,s,n,aspect,pose,expected)
                records.append((uid,signer,kind,l,s,n,feat,base,target))
        print(len(records),len(groups),flush=True)
    assert not groups
    np.savez(CACHE,**dict(zip('uid signer kind start side length features base target'.split(),map(np.asarray,zip(*records)))))


def run():
    import json
    import torch
    from torch import nn
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from analysis.adaptive_report import bootstrap
    torch.set_num_threads(2)
    with np.load(CACHE) as z:
        uid,signer,kind,start,side,n,x,base,target = [z[k] for k in
            'uid signer kind start side length features base target'.split()]
    valid = np.arange(3)<n[:,None]
    y = (target-base).reshape(len(x),3,63)
    keep = np.zeros(len(x),bool)
    keys = list(zip(uid,start,side,n))
    seen = set()
    for i,key in enumerate(keys):
        if kind[i]!='video' and key not in seen:
            seen.add(key)
            keep[i] = True
    pred = {'adaptive':base}
    for name in ['ridge','mlp','tcn']:
        pred[name] = np.full_like(base,np.nan)
    folds = np.full(len(x),-1)
    for fold,(a,b) in enumerate(GroupKFold(5).split(x,groups=signer)):
        a = a[keep[a]]
        assert not set(signer[a]).intersection(signer[b])
        folds[b] = fold
        obs = x[a][valid[a]]
        mean,std = obs.mean(0),obs.std(0).clip(1e-6)
        z = np.clip((x-mean)/std,-6,6)*valid[...,None]
        ridge = Ridge(alpha=1000).fit(z[a][valid[a]],y[a][valid[a]])
        pred['ridge'][b] = base[b]+ridge.predict(z[b].reshape(-1,x.shape[2])).reshape(base[b].shape)
        np.savez(ROOT/f'fold{fold}.npz',mean=mean,std=std,coef=ridge.coef_,bias=ridge.intercept_)
        inp,out,mask = map(torch.from_numpy,(z,y,valid))
        for name in ['mlp','tcn']:
            torch.manual_seed(42+fold)
            k = 1 if name=='mlp' else 3
            model = nn.Sequential(nn.Conv1d(x.shape[2],64,1),nn.SiLU(),nn.Dropout(.1),
                                  nn.Conv1d(64,64,k,padding=k//2),nn.SiLU(),nn.Conv1d(64,63,1))
            opt = torch.optim.AdamW(model.parameters(),lr=.003)
            rng = np.random.default_rng(42+fold)
            for epoch in range(12):
                for idx in np.array_split(rng.permutation(a),int(np.ceil(len(a)/256))):
                    opt.zero_grad()
                    residual = model(inp[idx].transpose(1,2)).transpose(1,2)
                    loss = nn.functional.smooth_l1_loss(residual[mask[idx]],out[idx][mask[idx]],beta=2.)
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                r = model(inp[b].transpose(1,2)).transpose(1,2).numpy()
                pred[name][b] = base[b]+r.reshape(base[b].shape)
            torch.save(model.state_dict(),ROOT/f'{name}{fold}.pt')
            print(fold,name,len(a),len(b),flush=True)
    assert (folds>=0).all()
    report = {}
    for group in ('random','model','video'):
        ix = kind==group
        ci = bootstrap(signer[ix])
        report[group] = dict(intervals=int(ix.sum()),signers=len(set(signer[ix])))
        for name,q in pred.items():
            assert np.isfinite(q).all()
            diff = (q-target)*valid[...,None,None]
            err = np.linalg.norm(diff,axis=-1).mean(-1)
            mp = err.sum(1)/n
            fail = err.max(1)>10
            if name=='adaptive':
                ref,failed = mp,fail
            report[group][name] = dict(mpjpe=ci(mp[ix]),delta=ci((mp-ref)[ix]),
                z_mae=ci((np.abs(diff[...,2]).mean(-1).sum(1)/n)[ix]),
                failures=int(fail[ix].sum()),fixed=int((ix & failed & ~fail).sum()),
                new=int((ix & ~failed & fail).sum()),
                by_length=[float(mp[ix & (n==j)].mean()) for j in (1,2,3)])
        print(group,report[group],flush=True)
    np.savez(ROOT/'oof.npz',folds=folds,keep=keep,**{k:v*valid[...,None,None] for k,v in pred.items()})
    (ROOT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    if not CACHE.exists():
        prepare()
    run()
