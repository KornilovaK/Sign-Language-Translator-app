"""E2 auxiliary training with masked kinematic proxies, never anatomical labels."""
import torch
from torch import nn
from torch.nn import functional as F
from architectures.multitask import MODELS,targets
from architectures.skeleton_candidates import candidate
from architectures.temporal_pool import temporal_pool

GT = {'GT'+name[1:]:tasks for name,tasks in MODELS.items()}
GT.update(GT7=('activity',),GT8=('near',),GT9=GT['GT6']+('activity','near'))
ORDER=('GT0','GT7','GT8','GT5','GT4','GT6','GT9','GT1','GT2','GT3')


@torch.no_grad()
def interaction(x,lengths,mean,std):
    """Per-slot movement and inter-hand proximity in 8 temporal bins."""
    real=torch.arange(x.size(1),device=x.device)[None,:]<lengths[:,None]
    visible=real[...,None] & x[...,220:222].bool() & x[...,222:224].bool() & x[...,224:225].bool()
    points=(x[...,126:210]*std[126:210]+mean[126:210]).unflatten(-1,(2,21,2))
    anchors=points[...,::4,:]
    distance=(anchors[:,:,0,:,None]-anchors[:,:,1,None,:]).norm(dim=-1).amin((-1,-2))
    pair=visible.all(-1)
    # Median over three frames reduces jitter. No differences across gaps.
    wrist=points[...,0,:]
    xyz=x[...,225:351].unflatten(-1,(2,21,3))
    palm=(xyz[...,9,:]-xyz[...,0,:]).norm(dim=-1)
    measured=visible & x[...,351:353].bool() & (palm>.1)
    ext=(xyz[...,4::4,:]-xyz[...,:1,:]).norm(dim=-1)/palm.clamp_min(.1)[...,None]
    def diff(a):
        return a-a.roll(1,1)
    def consecutive(a):
        v=a & a.roll(1,1)
        v[:,0]=False
        return v
    def smooth(v,mask):
        value=v.masked_fill(~mask,0)
        return F.pad(value.transpose(1,2),(1,1),mode='replicate').unfold(2,3,1).median(-1).values.transpose(1,2)
    step=diff(wrist).norm(dim=-1)
    change=diff(ext).abs().mean(-1)
    valid=consecutive(visible)&(step<.55)
    fingers=consecutive(measured)&(change<.65)
    speed=smooth(step,valid)
    flex=smooth(change,fingers)
    active=valid & ((speed>=.045)|(fingers & (flex>=.085)))
    # A quiet hand near another hand can be a support. Abstain there.
    quiet=valid & fingers & (speed<=.015) & (flex<=.035) & pair[...,None] & (distance[...,None]>.35)
    def pool(value,mask):
        support=temporal_pool(mask.float(),lengths)
        total=temporal_pool((value&mask).float(),lengths)
        return total/support.clamp_min(1e-6),support>=.5
    return {'activity':pool(active,active|quiet),
            'near':pool((distance<.15)[...,None],(pair&((distance<.15)|(distance>.30)))[...,None])}


class TransformerTasks(nn.Module):
    def __init__(self,classes,mean,std,arm,groups=None):
        super().__init__()
        self.backbone=candidate('attention',classes,mean,std)
        self.tasks=GT[arm]
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32))
        dims={'shape':10,'motion':4,'relation':1,'activity':2,'near':1}
        with torch.random.fork_rng(devices=[]):
            heads={k:nn.Linear(128,d) for k,d in dims.items()}
            if 'logos' in self.tasks:
                if groups is None or len(groups)!=classes:
                    raise ValueError('Missing Logos mapping')
                self.register_buffer('groups',torch.tensor(groups,dtype=torch.long))
                heads['logos']=nn.Linear(1024,max(groups)+1)
        self.heads=nn.ModuleDict({k:heads[k] for k in self.tasks})

    def forward(self,x,lengths):
        return self.backbone(x,lengths)

    def supervised(self,x,lengths,y):
        logits,h=self.backbone(x,lengths,return_sequence=True)
        pooled=temporal_pool(h,lengths)
        truth={}
        if set(self.tasks)&{'motion','shape','relation'}:
            truth.update(targets(x,lengths,self.mean,self.std))
        if set(self.tasks)&{'activity','near'}:
            truth.update(interaction(x,lengths,self.mean,self.std))
        losses={}
        for key,head in self.heads.items():
            if key=='logos':
                group=self.groups[y]
                losses[key]=F.cross_entropy(head(pooled.flatten(1)),group,ignore_index=-1,reduction='sum')/(group>=0).sum().clamp_min(1)
                continue
            value,mask=truth[key]
            pred=head(pooled)
            if key in ('activity','near'):
                err=F.binary_cross_entropy_with_logits(pred,value.clamp(0,1),reduction='none')
            else:
                err=F.smooth_l1_loss(pred,value,reduction='none',beta=.2)
            losses[key]=(err*mask).sum()/mask.sum().clamp_min(1)
        return logits,losses
