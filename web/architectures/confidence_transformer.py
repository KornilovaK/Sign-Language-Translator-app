"""Per-hand confidence on D6 world features. Keep image and pose unchanged."""
import torch
from torch import nn
from architectures.skeleton_candidates import candidate

MODES = {'HT0':'measured','HT3':'all','HT4':'hard','HT5':'soft','HT5w':'weighted'}


class ConfidenceInput(nn.Module):
    def __init__(self, base, mode):
        super().__init__()
        self.base = base
        self.mode = mode
        self.extra = nn.Parameter(torch.zeros(base.world.out_features, 4))

    def encode(self, x):
        if x.shape[-1] != 373:
            raise ValueError('Expected H world repairs and confidence')
        repaired = x[...,353:355].bool()
        q = x[...,355:].unflatten(-1,(2,9))[...,0].clamp(0,1)
        keep = x[...,351:353].bool()
        if self.mode == 'measured':
            keep = keep & ~repaired
        elif self.mode == 'hard':
            keep = keep & (~repaired | (q >= .9))
        flag = (repaired & keep).float()
        score = flag*(q-1) if self.mode == 'soft' else torch.zeros_like(flag)
        weight = torch.where(repaired,q,1.) if self.mode == 'weighted' else torch.ones_like(q)
        world = x[...,225:351].unflatten(-1,(2,63)) * (keep*weight).unsqueeze(-1)
        return torch.cat((x[...,:225],world.flatten(-2),keep.float()),-1), torch.cat((flag,score),-1)

    def forward(self,x):
        features, context = self.encode(x)
        return self.base(features) + nn.functional.linear(context,self.extra)


def transformer(name, classes, mean, std):
    net = candidate('attention',classes,mean,std)
    net.model.input = ConfidenceInput(net.model.input,MODES[name])
    return net
