"""Materialize one D variant per clip from common immutable tracks."""
import numpy as np
import torch
from torch import nn

JOBS = tuple(f'D{i}' for i in range(7))


def render(name,original,fused,world,flags,mean,std):
    if name not in JOBS:
        raise ValueError(name)
    x = (original if name=='D0' else fused).copy()
    n = len(x)
    extra = np.zeros((n,128),dtype=np.float32)
    src = flags[:,:2]
    if name=='D1':
        for s in range(2):
            missing = src[:,s]!=1
            x[missing,63*s:63*s+63] = 0
            x[missing,126+42*s:168+42*s] = 0
            x[missing,220+s] = 0
            x[missing,222+s] = 0
    if name in ('D3','D4','D5','D6'):
        keep = src==1
        if name=='D3':
            keep = src>0
        if name in ('D4','D5'):
            keep |= flags[:,2:4].astype(bool)
        xyz = extra[:,:126].reshape(n,2,63)
        xyz[:] = world.reshape(n,2,63)*20
        xyz[~keep] = 0
        extra[:,126:] = keep
    if name=='D5':
        flip = flags[:,4].astype(bool)
        if flip.any():
            for lo,hi,bit in [(0,126,220),(126,210,222)]:
                # Each hand slot was standardized separately.
                raw = x[flip,lo:hi]*std[lo:hi]+mean[lo:hi]
                raw = raw.reshape(-1,2,(hi-lo)//2)[:,::-1].reshape(-1,hi-lo)
                x[flip,bit:bit+2] = x[flip,bit:bit+2][:,::-1]
                valid = x[flip,bit:bit+2].repeat((hi-lo)//2,axis=1)
                x[flip,lo:hi] = (raw-mean[lo:hi])/std[lo:hi]*valid
            xyz[flip] = xyz[flip,::-1]
            extra[flip,126:] = extra[flip,126:][:,::-1]
    return np.concatenate((x,extra),axis=1)


class WorldInput(nn.Module):
    """Zero-initialized residual preserves the B2 forward pass with masked 3D."""
    def __init__(self,linear):
        super().__init__()
        self.image = linear
        with torch.random.fork_rng(devices=[]):
            self.world = nn.Linear(128,linear.out_features,bias=False)
        nn.init.zeros_(self.world.weight)

    def forward(self,x):
        return self.image(x[...,:225])+self.world(x[...,225:])
