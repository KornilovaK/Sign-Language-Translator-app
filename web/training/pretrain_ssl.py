"""Self-supervised TCN pretraining on D6 train clips only, no class targets."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from training.slovo_runtime import Sequences,config
from training.variants import build_model
from preprocessing.slovo_data import DATA,SERIES_D

MODES = ('span','hand','mixed')


def collate(batch):
    xs = [x for x,_ in batch]
    return nn.utils.rnn.pad_sequence(xs,batch_first=True),torch.tensor(list(map(len,xs)))


def hide(x,lengths,mode,generator):
    """Random contiguous blocks. Clear every view of the same hidden hand."""
    b,t,_ = x.shape
    frames = torch.arange(t,device=x.device)[None,:,None]
    valid = (frames<lengths[:,None,None]) & x[...,220:222].bool()
    u = torch.rand((b,4),generator=generator,device=x.device)
    width = (lengths*(.12+.16*u[:,0])).round().long().clamp_min(1)
    # Center on a visible frame. An empty clip contributes zero.
    centers = (torch.rand(valid.shape,generator=generator,device=x.device)*valid).flatten(1).argmax(1)
    start = (centers//2-width//2).clamp_min(0).minimum(lengths-width)
    span = (frames>=start[:,None,None]) & (frames<(start+width)[:,None,None])
    both = torch.full_like(width,mode=='span',dtype=torch.bool) if mode!='mixed' else u[:,1]<.5
    selected = torch.arange(2,device=x.device)[None,:]==(centers%2)[:,None]
    mask = valid & span & (both[:,None,None] | selected[:,None,:])
    z = x.clone()
    for lo,hi in ((0,126),(126,210),(220,222),(222,224),(225,351),(351,353)):
        z[...,lo:hi].view(b,t,2,-1).masked_fill_(mask[...,None],0)
    return z,mask


def loss(model,decoder,x,lengths,mode,rng):
    z,hidden = hide(x,lengths,mode,rng)
    h = model(z,lengths,return_sequence=True)
    pred = decoder(h).reshape(*hidden.shape,105)
    target = torch.cat([x[...,126:210].reshape(*hidden.shape,42),
                        x[...,225:351].reshape(*hidden.shape,63)],-1)
    bits = torch.stack([x[...,222:224],x[...,351:353]],-1).bool() & hidden[...,None]
    err = F.smooth_l1_loss(pred,target,reduction='none',beta=.2)
    err = torch.stack([err[...,:42].mean(-1),err[...,42:].mean(-1)],-1)
    return (err*bits).sum(),bits.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode',choices=MODES,default='mixed')
    p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--seed',type=int,default=20261220)
    p.add_argument('--pilot',action='store_true')
    args = p.parse_args()
    if SERIES_D!='D6' or args.epochs<1:
        p.error('Requires D6 and positive epochs')
    torch.set_num_threads(2)
    device = 'cpu' if args.pilot else 'cuda'
    torch.manual_seed(args.seed)
    cfg,digest = config()
    ds = Sequences('train')
    people = sorted({r['signer'] for r in ds.rows})
    np.random.default_rng(581).shuffle(people)
    held = set(people[:8])
    ids = [[],[]]
    for i,r in enumerate(ds.rows):
        ids[int(r['signer'] in held)].append(i)
    for i,v in enumerate(ids):
        np.random.default_rng(581+i).shuffle(v)
        if args.pilot:
            ids[i] = v[:128 if i else 512]
    train,dev = [DataLoader(Subset(ds,v),batch_size=32,shuffle=i==0,collate_fn=collate,
                            generator=torch.Generator().manual_seed(args.seed)) for i,v in enumerate(ids)]
    model = build_model('tcn',len(cfg['labels']),True,relations=True).to(device)
    decoder = nn.Linear(128,210).to(device)
    params = list(model.parameters())+list(decoder.parameters())
    opt = torch.optim.AdamW(params,lr=.001,weight_decay=.001)
    dest = DATA/'runs'/('SSL_pilot' if args.pilot else 'SSL')/str(args.seed)/args.mode
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/'encoder.pt'
    if path.exists():
        raise FileExistsError(path)
    best = float('inf')
    print(device,args,len(ids[0]),len(ids[1]),flush=True)
    for epoch in range(args.epochs+1):
        metrics = {}
        for training,loader in ((True,train),(False,dev)):
            if epoch==0 and training:
                continue
            model.train(training)
            rng = torch.Generator(device=device).manual_seed(args.seed+epoch if training else 581)
            total = count = 0
            with torch.set_grad_enabled(training):
                for x,l in loader:
                    err,n = loss(model,decoder,x.to(device),l.to(device),args.mode,rng)
                    if training:
                        opt.zero_grad(set_to_none=True)
                        (err/n.clamp_min(1)).backward()
                        nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
                        opt.step()
                    total += err.detach()
                    count += n
            metrics['train' if training else 'dev'] = (total/count).item()
        print(epoch,metrics,flush=True)
        with (dest/'history.jsonl').open('a') as f:
            print(json.dumps(dict(epoch=epoch,**metrics)),file=f)
        if epoch and metrics['dev']<best:
            best = metrics['dev']
            state = {k:v for k,v in model.state_dict().items() if not k.startswith('model.head.')}
            torch.save(dict(encoder=state,epoch=epoch,dev=best,digest=digest,**vars(args)),dest/'best.tmp')
    (dest/'best.tmp').replace(path)


if __name__=='__main__':
    main()
