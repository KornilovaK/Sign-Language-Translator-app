"""F0–F4: same E4 graph, different policies for sparse MLP repairs."""
import torch
from torch import nn
from architectures.graph_candidates import GraphCandidate
from architectures.temporal_pool import temporal_pool


class ConfidenceGCN(GraphCandidate):
    def __init__(self,classes,mean,std,strategy):
        super().__init__(classes,mean,std,'graph')
        if strategy not in ('measured','all','hard','soft','weighted'):
            raise ValueError(strategy)
        self.strategy = strategy
        self.register_buffer('region',torch.tensor([1]+sum(([k]*4 for k in range(2,7)),[])))
        # Same initialization, parameter count and random-number stream across arms.
        self.context = nn.Linear(5,32,bias=False)
        nn.init.zeros_(self.context.weight)

    def encode(self,x,lengths):
        if x.shape[-1]!=373:
            raise ValueError('Expected D6 plus two repair flags and 18 scores')
        feat,_,_,mask = self.inputs(x[...,:353],lengths)
        repaired = x[...,353:355].bool().repeat_interleave(21,-1) & mask[...,:42,0]
        scores = x[...,355:].reshape(*x.shape[:2],2,9)
        part = scores.index_select(-1,self.region).flatten(-2)
        xy,z = (scores[...,i].repeat_interleave(21,-1) for i in (7,8))
        quality = torch.stack([part,xy,z],-1).clamp(0,1)
        quality = torch.where(repaired[...,None],quality,torch.ones_like(quality))
        keep = torch.ones_like(quality,dtype=torch.bool)
        if self.strategy=='measured':
            keep = (~repaired)[...,None].expand_as(keep)
        elif self.strategy=='hard':
            keep = (part[...,None]>=.9) & (quality[...,[1,1,2]]>=.9)
            keep = keep | ~repaired[...,None]
        world = feat[...,:42,5:8].masked_fill(~keep,0)
        avail = keep & feat[...,:42,9:10].bool()
        hands = torch.cat([feat[...,:42,:5],world,feat[...,:42,8:9],
                           avail.any(-1,keepdim=True).float()],-1)
        feat = torch.cat([hands,feat[...,42:,:]],2)
        extra = torch.zeros_like(feat[...,:5])
        if self.strategy=='soft':
            extra[...,:42,:3] = (quality-1)*repaired[...,None]
        if self.strategy=='hard':
            extra[...,:42,3:] = (~keep[...,[0,2]]).float()
        # Keep an observed/recovered distinction in every arm using repairs.
        if self.strategy!='measured':
            extra[...,:42,3:] += repaired[...,None].float()
        weight = None
        if self.strategy=='weighted':
            q = torch.minimum(quality[...,0],(2*quality[...,1]+quality[...,2])/3)
            weight = torch.cat([q,torch.ones_like(mask[...,42:,0],dtype=q.dtype)],2)[...,None]
        return feat,extra,mask,weight

    def forward(self,x,lengths):
        feat,extra,mask,weight = self.encode(x,lengths)
        h = (self.project(feat)+self.identity+self.context(extra)).masked_fill(~mask,0)
        degree = (self.graph@mask.float()).clamp_min(1e-6)
        for block in self.blocks:
            h = block(h,mask,self.graph,degree,weight)
        h = self.norm(h).masked_fill(~mask,0)
        parts = [a.mean(2) for a in h.split((21,21,5),2)]
        return self.head(temporal_pool(torch.cat(parts,-1),lengths))
