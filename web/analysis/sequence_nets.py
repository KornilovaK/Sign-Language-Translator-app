"""Offline reconstruction with shared weights across hands and held-out signers."""
import time
import numpy as np
import torch
from torch import nn
from analysis.sequence_data import ROOT, PARENT, LENGTHS
from analysis.gap_study import SEED


def inputs(h, wrist, radius):
    # h: batch x time x 21 x 2. Pose wrist is a separate, always observed signal.
    centre = h.shape[1]//2
    t = torch.arange(h.shape[1],device=h.device)[None,:]
    mask = (t-centre).abs()<radius[:,None]
    idx = torch.arange(len(h),device=h.device)
    left,right = h[idx,centre-radius], h[idx,centre+radius]
    frac = ((t-centre)/radius[:,None]+1)*.5
    base = torch.lerp(left[:,None],right[:,None],frac[...,None,None])
    base = torch.where(mask[...,None,None],base,h)
    offset = wrist-base[:,:,0]
    guide = base+offset[:,:,None]*mask[...,None,None]
    shape = base-base[:,:,:1]
    velocity = torch.diff(base,dim=1,prepend=base[:,:1])
    x = torch.cat((shape.flatten(2)*4,velocity.flatten(2)*12,offset*6,
                   mask[...,None].float(),frac[...,None],radius[:,None,None].expand(-1,h.shape[1],1)/5),2)
    return x,guide,mask


class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='BiGRU':
            self.encoder=nn.GRU(89,32,batch_first=True,bidirectional=True)
            self.head=nn.Linear(64,42)
        else:
            if kind=='Graph':
                adj=torch.eye(21)
                adj[range(1,21),PARENT]=1
                adj=adj+adj.T-torch.eye(21)
                self.register_buffer('adj',adj/adj.sum(1,keepdim=True))
                self.spatial=nn.Linear(8,4)
            layers=[]
            channels=89
            for d in (1,2,4):
                layers.extend([nn.Conv1d(channels,48,3,padding=d,dilation=d),nn.SiLU()])
                channels=48
            self.encoder=nn.Sequential(*layers)
            self.head=nn.Linear(48,42)

    def forward(self,x):
        if self.kind=='BiGRU':
            z=self.encoder(x)[0]
        else:
            if self.kind=='Graph':
                local=x[:,:,:84].reshape(*x.shape[:2],2,21,2).transpose(2,3).flatten(3)
                spatial=torch.nn.functional.silu(self.spatial(torch.cat([local,self.adj@local],-1)))
                x=torch.cat([spatial.flatten(2),x[:,:,84:]],-1)
            z=self.encoder(x.transpose(1,2)).transpose(1,2)
        return self.head(z).unflatten(-1,(21,2))*.1


def run(kind,epochs=12):
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    z=np.load(ROOT/'windows.npz')
    h=torch.from_numpy(z['hands']).transpose(1,2).reshape(-1,11,21,2)
    wrist=torch.from_numpy(z['wrists']).transpose(1,2).reshape(-1,11,2)
    folds=torch.from_numpy(z['fold']).repeat_interleave(2)
    out=np.lib.format.open_memmap(ROOT/(kind+'.npy'),mode='w+',dtype='f',
                                  shape=(len(h),5,11,21,2))
    out[:] = np.nan
    for fold in range(5):
        train=torch.where(folds!=fold)[0]
        test=torch.where(folds==fold)[0]
        model=Net(kind)
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        gen=torch.Generator().manual_seed(SEED+fold)
        for epoch in range(epochs):
            if epoch==epochs*3//4:
                opt.param_groups[0]['lr']=.001
            for i in train[torch.randperm(len(train),generator=gen)].split(256):
                radius=torch.randint(1,6,(len(i),),generator=gen)
                x,guide,mask=inputs(h[i],wrist[i],radius)
                pred=guide+model(x)
                err=(pred-h[i]).norm(dim=-1).mean(-1)
                loss=((err*mask).sum(1)/mask.sum(1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch==0 and fold==0:
                print(kind,'epoch one',time.monotonic()-start,flush=True)
        model.eval()
        with torch.no_grad():
            for i in test.split(256):
                for j in range(len(LENGTHS)):
                    x,guide,mask=inputs(h[i],wrist[i],torch.full_like(i,j+1))
                    out[i.numpy(),j]=(guide+model(x)*mask[...,None,None]).numpy()
        torch.save(model.state_dict(),ROOT/f'{kind}-{fold}.pt')
        print(kind,fold,round(time.monotonic()-start,2),flush=True)
    out.flush()


if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or ['BiGRU','TCN','Graph']:
        run(name)
