"""E4–E6: 47-node graphs with independent image, pose and metric validity."""
import torch
from torch import nn
from architectures.stgcn import adjacency,GraphBlock
from architectures.temporal_pool import temporal_pool

ANCHORS = [0,4,8,12,16,20,21,25,29,33,37,41,42]
PARENTS = [0,0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19]


class DynamicLinks(nn.Module):
    """Content-dependent links among wrists, fingertips and nose only."""
    def __init__(self,width):
        super().__init__()
        self.register_buffer('index',torch.tensor(ANCHORS))
        self.qk = nn.Linear(width,16,bias=False)
        self.value = nn.Linear(width,width,bias=False)
        self.gain = nn.Parameter(torch.tensor(.1))

    def weights(self,h,mask):
        a = h.index_select(2,self.index)
        keep = mask.index_select(2,self.index)
        q,k = self.qk(a).chunk(2,dim=-1)
        logits = q@k.transpose(-2,-1)/(8**.5)
        valid = keep & keep.transpose(-2,-1)
        weights = logits.masked_fill(~valid,-1e4).softmax(-1)
        return weights.masked_fill(~valid,0)

    def forward(self,h,mask):
        v = self.value(h.index_select(2,self.index))
        update = self.weights(h,mask)@v
        return h.index_add(2,self.index,self.gain.tanh()*update)


class GraphCandidate(nn.Module):
    def __init__(self,classes,mean,std,variant):
        super().__init__()
        if variant not in ('graph','adaptive_gcn','multi_gcn'):
            raise ValueError(variant)
        self.variant = variant
        self.register_buffer('mean',torch.as_tensor(mean[:220],dtype=torch.float32))
        self.register_buffer('std',torch.as_tensor(std[:220],dtype=torch.float32))
        self.register_buffer('graph',adjacency())
        self.register_buffer('parent',torch.tensor(PARENTS+[21+i for i in PARENTS]+[42,42,42,43,44]))
        self.identity = nn.Parameter(torch.randn(47,32)*.02)
        self.project = nn.Linear(10,32)
        self.blocks = nn.ModuleList(GraphBlock(32,d) for d in (1,2,4,8,16,32))
        if variant=='adaptive_gcn':
            self.links = nn.ModuleList(DynamicLinks(32) for _ in range(2))
        if variant=='multi_gcn':
            self.aux = nn.ModuleList(nn.Sequential(nn.Linear(10,16),nn.GELU()) for _ in range(2))
            self.branches = nn.ModuleList(GraphBlock(16,1) for _ in range(2))
            self.fusion = nn.Linear(64,32)
        self.norm = nn.LayerNorm(32)
        self.head = nn.Sequential(nn.Flatten(),nn.Linear(8*3*32,256),nn.GELU(),nn.Dropout(.3),nn.Linear(256,classes))

    def inputs(self,x,lengths):
        b,t,d = x.shape
        if d!=353:
            raise ValueError('Expected 353 D features')
        active = torch.arange(t,device=x.device)[None,:]<lengths[:,None]
        def expand(bits):
            return (bits.bool() & active[...,None]).repeat_interleave(21,-1)
        present = expand(x[...,220:222])
        anchored = expand(x[...,222:224]) & present
        metric = expand(x[...,351:353]) & present
        body = (x[...,224:225].bool() & active[...,None]).expand(-1,-1,5)
        mask = torch.cat([present,body],2)[...,None]
        def groups(a):
            image = a[...,:126].reshape(b,t,42,3)
            relative = a[...,126:210].reshape(b,t,42,2)
            world = x[...,225:351].reshape(b,t,42,3)
            torso = a[...,210:220].reshape(b,t,5,2)
            return torch.cat([torch.cat([image,relative,world],-1),
                              torch.cat([x.new_zeros(b,t,5,3),torso,x.new_zeros(b,t,5,3)],-1)],2)
        pose = torch.cat([anchored,body],2)[...,None]
        zero = torch.zeros_like(body)
        xyz = torch.cat([metric,zero],2)[...,None]
        valid = torch.cat([torch.cat([present,zero],2)[...,None].expand(-1,-1,-1,3),
                           pose.expand(-1,-1,-1,2),xyz.expand(-1,-1,-1,3)],-1)
        value = groups(x).masked_fill(~valid,0)
        coords = groups(x[...,:220]*self.std+self.mean).masked_fill(~valid,0)
        return torch.cat([value,pose,xyz],-1),coords,valid,mask

    def forward(self,x,lengths):
        feat,coords,valid,mask = self.inputs(x,lengths)
        h = (self.project(feat)+self.identity).masked_fill(~mask,0)
        degree = (self.graph@mask.float()).clamp_min(1e-6)
        if self.variant=='multi_gcn':
            streams = [h]
            for i,(proj,block) in enumerate(zip(self.aux,self.branches)):
                if i==0:
                    ref = coords.index_select(2,self.parent)
                    ok = valid & valid.index_select(2,self.parent)
                else:
                    ref = torch.roll(coords,1,1)
                    ok = valid & torch.roll(valid,1,1)
                    ok[:,0] = False
                diff = (coords-ref).masked_fill(~ok,0)
                stream_mask = ok.any(-1,keepdim=True)
                features = torch.cat([diff,ok[...,3:4],ok[...,5:6]],-1)
                z = proj(features).masked_fill(~stream_mask,0)
                streams.append(block(z,stream_mask,self.graph,(self.graph@stream_mask.float()).clamp_min(1e-6)))
            h = self.fusion(torch.cat(streams,-1)).masked_fill(~mask,0)
        for i,block in enumerate(self.blocks):
            h = block(h,mask,self.graph,degree)
            if self.variant=='adaptive_gcn' and i in (1,3):
                h = self.links[i//2](h,mask)
        h = self.norm(h).masked_fill(~mask,0)
        parts = [a.mean(2) for a in h.split((21,21,5),2)]
        return self.head(temporal_pool(torch.cat(parts,-1),lengths))
