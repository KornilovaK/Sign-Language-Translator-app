"""Optional clip-wide train transforms and masked geometric features."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


AUGMENTATION = "paired-clip-v1"


def augment(x, mean, std, rng, aspect):
    # Restore pre-standardization units. Only absolute hand coordinates
    # change under common translation/zoom; body-relative coordinates cancel.
    z=x.numpy().copy()
    mask=z[:,220:222].astype(bool)
    h=(z[:,:126]*std[:126]+mean[:126]).reshape(-1,2,21,3)
    if rng.random()<0.8 and mask.any():
        scale=rng.uniform(.94,1.06)
        # x,y are measured in units of image height. Both hands move together.
        bounds=np.array([aspect,1.0])
        center=bounds/2
        shift=rng.uniform(-.04,.04,2)*bounds
        h[...,:2]=(h[...,:2]-center)*scale+center+shift
        h[...,2]*=scale
        observed=h[mask][...,:2]
        if (observed>=0).all() and (observed<=bounds).all():
            z[:,:126]=(h.reshape(len(z),126)-mean[:126])/std[:126]
            z[:,:126].reshape(-1,2,63)[~mask]=0
    if rng.random()<.8:
        n=max(1,round(len(z)/rng.uniform(.9,1.1)))
        z=z[np.linspace(0,len(z)-1,n).round().astype(int)]
    return torch.from_numpy(z)


class Geometry(nn.Module):
    """Residual projection preserves input layout, masks and missing slots."""
    def __init__(self, model, mean, std, relations=False):
        super().__init__()
        self.model=model
        self.register_buffer('mean',torch.as_tensor(mean[:126],dtype=torch.float32))
        self.register_buffer('std',torch.as_tensor(std[:126],dtype=torch.float32))
        # 20 bones, 15 cosines, 10 tip distances, 3 palm normal,
        # 63 frame differences and 63 second differences, per hand.
        self.project=nn.Linear(174,63,bias=False)
        nn.init.zeros_(self.project.weight)
        self.relations = relations
        if relations:
            self.register_buffer("body_mean", torch.as_tensor(mean[126:212], dtype=torch.float32))
            self.register_buffer("body_std", torch.as_tensor(std[126:212], dtype=torch.float32))
            self.register_buffer("anchors", torch.tensor([0, 4, 8, 12, 16, 20]))
            self.context = nn.Linear(44, 63, bias=False)
            nn.init.zeros_(self.context.weight)
        self.register_buffer('tip_pairs',torch.triu_indices(5,5,1))

    def distances(self, x, valid):
        # Recover shoulder-width units before computing planar distances.
        coords = x[..., 126:212] * self.body_std + self.body_mean
        points = coords[..., :84].reshape(*valid.shape, 21, 2).index_select(-2, self.anchors)
        nose = coords[..., None, None, 84:86]
        anchored = valid & x[..., 222:224].bool() & x[..., 224:225].bool()
        paired = anchored & anchored.flip(-1)
        to_nose = (points - nose).norm(dim=-1).masked_fill(~anchored[..., None], 0)
        other = points.flip(2)
        between = (points.unsqueeze(-2) - other.unsqueeze(-3)).norm(dim=-1).flatten(-2)
        between = between.masked_fill(~paired[..., None], 0)
        return torch.cat((to_nose, between, anchored[..., None].float(),
                          paired[..., None].float()), dim=-1)

    def forward(self,x,lengths,return_features=False,return_sequence=False):
        b,t,_=x.shape
        valid=x[...,220:222].bool() & (torch.arange(t,device=x.device)[None,:,None]<lengths[:,None,None])
        h=(x[...,:126]*self.std+self.mean).reshape(b,t,2,21,3)
        h=h.masked_fill(~valid[...,None,None],0)
        root=h[...,:1,:]
        scale=(h[...,9:10,:]-root).norm(dim=-1,keepdim=True).clamp_min(.005)
        fingers=((h[...,1:,:]-root)/scale).reshape(b,t,2,5,4,3)
        bones=torch.diff(fingers,dim=-2,prepend=torch.zeros_like(fingers[...,:1,:]))
        directions=F.normalize(bones,dim=-1,eps=1e-6)
        angles=(directions[...,:-1,:]*directions[...,1:,:]).sum(-1)
        tips=fingers[...,-1,:]
        dist=(tips[...,self.tip_pairs[0],:]-tips[...,self.tip_pairs[1],:]).norm(dim=-1)
        normal=F.normalize(torch.linalg.cross(fingers[...,1,0,:],fingers[...,4,0,:]),dim=-1,eps=1e-6)
        def delta(a,m):
            prev=torch.roll(m,1,1)
            prev[:,0]=False
            both=m & prev
            return (a-torch.roll(a,1,1)).masked_fill(~both[...,None,None],0),both
        v,both=delta(h,valid)
        acc,_=delta(v,both)
        features=torch.cat([bones.norm(dim=-1).flatten(-2),angles.flatten(-2),dist,normal,
                            (v/scale).flatten(-2),(acc/scale).flatten(-2)],-1)
        residual=self.project(features.clamp(-10,10)).masked_fill(~valid[...,None],0)
        if self.relations:
            residual = residual + self.context(self.distances(x, valid).clamp_max(10))
        inp = torch.cat([x[...,:126]+residual.flatten(-2),x[...,126:]],-1)
        if return_sequence:
            return self.model(inp,lengths,return_sequence=True)
        if return_features:
            return self.model(inp,lengths,return_features=True)
        return self.model(inp,lengths)


def build_model(name,classes,geometry=False,dropout=None,relations=False):
    from architectures.slovo_models import MODELS
    from preprocessing.slovo_data import OUT, SERIES_D
    from training.series_e import MODELS as E_MODELS
    if name.startswith('G'):
        import os
        from architectures.multitask import MultiTask
        if os.getenv('SLOVO_G')!=name or SERIES_D!='D6' or not geometry or not relations:
            raise ValueError('Use run_g.py')
        with np.load(OUT/'stats.npz') as stats:
            groups = None
            if name in ('G5','G6','GT5','GT6','GT9'):
                import json
                from training.logos import mapping
                groups = mapping(json.loads((OUT/'config.json').read_bytes())['labels'])
            if name.startswith('GT'):
                from architectures.gt import TransformerTasks
                return TransformerTasks(classes,stats['mean'],stats['std'],name,groups)
            return MultiTask(classes,stats['mean'],stats['std'],name,groups)
    if name.startswith(('F','H')):
        import os
        from training.series_f import MODELS as F_MODELS,H_MODELS
        if name.startswith('HT'):
            from architectures.confidence_transformer import transformer
            if os.getenv('SLOVO_F')!=name or SERIES_D!='D6' or not geometry or not relations:
                raise ValueError('Use run_ht.py')
            with np.load(OUT/'stats.npz') as stats:
                return transformer(name,classes,stats['mean'],stats['std'])
        if name.startswith('H'):
            F_MODELS = H_MODELS
        from architectures.confidence_gcn import ConfidenceGCN
        if os.getenv('SLOVO_F')!=name or SERIES_D!='D6':
            raise ValueError('Use run_f.py')
        with np.load(OUT/'stats.npz') as stats:
            return ConfidenceGCN(classes,stats['mean'],stats['std'],F_MODELS[name])
    if name in E_MODELS:
        if SERIES_D != 'D6' or not geometry or not relations or dropout is not None:
            raise ValueError('Use run_e.py with fixed D6 settings')
        from architectures.skeleton_candidates import candidate
        with np.load(OUT/'stats.npz') as stats:
            return candidate(E_MODELS[name],classes,stats['mean'],stats['std'])
    model=MODELS[name](classes)
    if dropout is not None:
        for layer in model.modules():
            if isinstance(layer,nn.Dropout):
                layer.p=dropout
    if geometry:
        with np.load(OUT/'stats.npz') as stats:
            model=Geometry(model,stats['mean'],stats['std'],relations)
    if SERIES_D:
        from training.series_d import WorldInput
        if name!='tcn' or not geometry or not relations:
            raise ValueError('Series D requires TCN, geometry and relations')
        model.model.input=WorldInput(model.model.input)
    return model
