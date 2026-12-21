"""Nested two-way cross-fitting on each outer training partition."""
import numpy as np
import torch
from analysis.sequence_nets import Net,inputs,SEED
from analysis.adaptive_data import ROOT,DEST


def generate():
    torch.set_num_threads(2)
    z=np.load(ROOT/'windows.npz')
    folds=z['fold'].repeat(2)
    h=torch.from_numpy(z['hands']).transpose(1,2).reshape(-1,11,21,2)
    w=torch.from_numpy(z['wrists']).transpose(1,2).reshape(-1,11,2)
    # Each outer fold has four other groups. Pair them, train on two and
    # predict the other two. Cache each distinct pair once across outer folds.
    for pair in pairs():
        for kind in ('BiGRU','TCN','Graph'):
            path=DEST/f'{kind}-{pair[0]}{pair[1]}.npy'
            train=torch.from_numpy(np.flatnonzero(np.isin(folds,pair)))
            test=torch.from_numpy(np.flatnonzero(~np.isin(folds,pair)))
            torch.manual_seed(SEED)
            model=Net(kind)
            opt=torch.optim.AdamW(model.parameters(),lr=.003)
            gen=torch.Generator().manual_seed(SEED)
            for epoch in range(12):
                if epoch==9: opt.param_groups[0]['lr']=.001
                for i in train[torch.randperm(len(train),generator=gen)].split(256):
                    x,guide,mask=inputs(h[i],w[i],torch.randint(1,6,(len(i),),generator=gen))
                    err=(guide+model(x)-h[i]).norm(dim=-1).mean(-1)
                    loss=((err*mask).sum(1)/mask.sum(1)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            model.eval()
            # Selector uses only observed context, so store labels, not trajectories.
            out=np.full((len(h)//2,5,3),np.nan,dtype='f')
            with torch.no_grad():
                for i in test.split(256):
                    for j in range(5):
                        x,guide,mask=inputs(h[i],w[i],torch.full_like(i,j+1))
                        e=(guide+model(x)-h[i]).norm(dim=-1).mean(-1)[:,5-j:6+j]
                        e=e.reshape(-1,2,2*j+1)
                        out[i[::2].numpy()//2,j]=torch.cat((e,e.amax(1,keepdim=True)),1).mean(-1).numpy()
            np.save(path,out)
            print(path.name,flush=True)


def partition(fold):
    rest=[i for i in range(5) if i!=fold]
    return (tuple(rest[:2]),tuple(rest[2:]))


def pairs():
    return sorted({p for i in range(5) for p in partition(i)})


if __name__=='__main__':
    generate()
