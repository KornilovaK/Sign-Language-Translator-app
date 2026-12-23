"""G: segment-level auxiliary supervision, with no extra deployment inputs."""
import torch
from torch import nn
from torch.nn import functional as F
from architectures.temporal_pool import temporal_pool
from architectures.skeleton_candidates import candidate

TASKS = ('shape','motion','relation')
MODELS = {'G0':(), 'G1':TASKS[:1], 'G2':TASKS[1:2], 'G3':TASKS[2:], 'G4':TASKS,
          'G5':('logos',), 'G6':TASKS+('logos',)}


def targets(x,lengths,mean,std):
    """Eight bins on the augmented timeline. Never bridge absent hands."""
    b,t,_ = x.shape
    real = torch.arange(t,device=x.device)[None,:]<lengths[:,None]
    seen = real[...,None] & x[...,220:222].bool()
    pose = seen & x[...,222:224].bool() & x[...,224:225].bool()
    wrist = (x[...,126:210]*std[126:210]+mean[126:210]).reshape(b,t,2,21,2)[...,0,:]
    xyz = x[...,225:351].reshape(b,t,2,21,3)
    measured = seen & x[...,351:353].bool()
    # Chord / articulated length for each finger, measured world only.
    fingers = xyz[...,1:,:].reshape(b,t,2,5,4,3)
    root = xyz[...,:1,:].unsqueeze(-3).expand(-1,-1,-1,5,-1,-1)
    bones = torch.diff(fingers,dim=-2,prepend=root).norm(dim=-1).sum(-1)
    extension = (fingers[...,-1,:]-root.squeeze(-2)).norm(dim=-1)/bones.clamp_min(1e-6)
    motion = torch.diff(wrist,dim=1,prepend=wrist[:,:1])
    consecutive = pose & pose.roll(1,1)
    consecutive[:,0] = False
    separation = (wrist[:,:,0]-wrist[:,:,1]).norm(dim=-1,keepdim=True)

    def pool(value,valid):
        valid = valid.expand_as(value).flatten(2)
        count = temporal_pool(valid.float(),lengths)
        value = temporal_pool(value.flatten(2).masked_fill(~valid,0),lengths)
        return value/count.clamp_min(1e-7),count>0

    return dict(shape=pool(extension,measured[...,None] & (bones>1e-5)),
                motion=pool((motion*10).clamp(-3,3),consecutive[...,None]),
                relation=pool(separation.clamp_max(4),pose.all(-1,keepdim=True)))


class MultiTask(nn.Module):
    def __init__(self,classes,mean,std,arm,groups=None):
        super().__init__()
        self.backbone = candidate('tcn',classes,mean,std)
        self.tasks = MODELS[arm]
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32))
        # All arms share the same RNG progression, including dropout.
        self.heads = nn.ModuleDict({k:nn.Linear(128,d) for k,d in zip(TASKS,(10,4,1))})

        if 'logos' in self.tasks:
            if groups is None or len(groups)!=classes:
                raise ValueError('Expected one Logos mapping per Slovo label')
            self.register_buffer('groups',torch.tensor(groups,dtype=torch.long))
            with torch.random.fork_rng(devices=[]):
                self.heads['logos'] = nn.Linear(8*128,max(groups)+1)

    def forward(self,x,lengths):
        return self.backbone(x,lengths)

    def supervised(self,x,lengths,y=None):
        pooled = self.backbone(x,lengths,return_features=True)
        logits = self.backbone.model.head(pooled)
        losses = {}
        if 'shape' in self.tasks or 'motion' in self.tasks or 'relation' in self.tasks:
            labels = targets(x,lengths,self.mean,self.std)
            for task in self.tasks:
                if task=='logos':
                    continue
                truth,mask = labels[task]
                pred = self.heads[task](pooled)
                error = F.smooth_l1_loss(pred,truth,reduction='none',beta=.2)
                losses[task] = (error*mask).sum()/mask.sum().clamp_min(1)
        if 'logos' in self.tasks:
            target = self.groups[y]
            scores = self.heads['logos'](pooled.flatten(1))
            losses['logos'] = F.cross_entropy(scores,target,ignore_index=-1,reduction='sum')/(target>=0).sum().clamp_min(1)
        return logits,losses
