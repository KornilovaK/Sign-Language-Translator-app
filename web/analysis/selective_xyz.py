"""Nested risk estimation. Fixed equal-weight coordinate blend, no tuning on video."""
import json
from itertools import combinations
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import Ridge
from catboost import CatBoostClassifier
from analysis.learn_xyz import ROOT,CACHE
from analysis.world_risk import fit

DIR = ROOT/'selective'
NAMES = ('adaptive','ridge','mlp','tcn','blend')


def net(name):
    k = 1 if name=='mlp' else 3
    return nn.Sequential(nn.Conv1d(265,64,1),nn.SiLU(),nn.Dropout(.1),
                         nn.Conv1d(64,64,k,padding=k//2),nn.SiLU(),nn.Conv1d(64,63,1))


def inner(data,a,b,seed,*,pair_only=False):
    x,base,y,n = [data[k] for k in ('features','base','target','length')]
    mask = np.arange(3)<n[:,None]
    obs = x[a][mask[a]]
    z = np.clip((x-obs.mean(0))/obs.std(0).clip(1e-6),-6,6)*mask[...,None]
    residual = (y-base).reshape(len(x),3,63)
    ridge = Ridge(alpha=1000).fit(z[a][mask[a]],residual[a][mask[a]])
    pred = dict(adaptive=base[b],ridge=base[b]+ridge.predict(z[b].reshape(-1,265)).reshape(base[b].shape))
    inp,out,valid = map(torch.from_numpy,(z,residual,mask))
    for name in (('mlp',) if pair_only else ('mlp','tcn')):
        torch.manual_seed(seed)
        model = net(name)
        opt = torch.optim.AdamW(model.parameters(),lr=.003)
        rng = np.random.default_rng(seed)
        for _ in range(12):
            for idx in np.array_split(rng.permutation(a),int(np.ceil(len(a)/256))):
                opt.zero_grad()
                r = model(inp[idx].transpose(1,2)).transpose(1,2)
                loss = nn.functional.smooth_l1_loss(r[valid[idx]],out[idx][valid[idx]],beta=2.)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            pred[name] = base[b]+model(inp[b].transpose(1,2)).transpose(1,2).numpy().reshape(base[b].shape)
    if pair_only:
        return pred['ridge'],pred['mlp']
    pred['blend'] = (pred['ridge']+pred['mlp'])/2
    return np.stack([((np.linalg.norm(pred[k]-y[b],axis=-1).mean(-1)*mask[b]).max(1)>10)
                     for k in NAMES],axis=1)


def train():
    DIR.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with np.load(CACHE) as z:
        data = dict(z)
    with np.load(ROOT/'oof.npz') as z:
        folds,keep = z['folds'],z['keep']
    s = data['signer']
    assert not np.any(keep & (data['kind']=='video'))
    for i,j in combinations(range(5),2):
        path = DIR/f'inner{i}{j}.npz'
        held = (folds==i)|(folds==j)
        a,b = np.flatnonzero(keep & ~held),np.flatnonzero(keep & held)
        assert not set(s[a]) & set(s[b])
        if not path.exists():
            bad = inner(data,a,b,42+5*i+j)
            np.savez(path,index=b,bad=bad)
        print('inner',i,j,flush=True)
    for i in range(5):
        tr = np.flatnonzero(keep & (folds!=i))
        test = np.flatnonzero(folds==i)
        assert not set(s[tr]) & set(s[test])
        labels = np.full((len(s),len(NAMES)),-1)
        for j in range(5):
            if j==i:
                continue
            with np.load(DIR/f'inner{min(i,j)}{max(i,j)}.npz') as z:
                idx = z['index']
                ok = folds[idx]==j
                labels[idx[ok]] = z['bad'][ok]
        assert (labels[tr]>=0).all()
        for k,name in enumerate(NAMES):
            model = fit(data['features'][tr,0,1:13],labels[tr,k])
            model.save_model(str(DIR/f'{name}{i}.cbm'))
        print('outer',i,flush=True)


if __name__=='__main__':
    train()
