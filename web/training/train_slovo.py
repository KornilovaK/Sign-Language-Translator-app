"""Train and select on validation only."""
import argparse
import os
import platform
import numpy as np
from collections import Counter
import json
import time
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from architectures.slovo_models import MODELS
from training.series_e import MODELS as E_MODELS
from training.variants import build_model, AUGMENTATION
from training.slovo_runtime import Sequences, collate, config, epoch, log
from preprocessing.slovo_data import DATA, SERIES_D

def signer_sampler(dataset, alpha, seed):
    """Weight the actual train indices, including all offline augmentation blocks."""
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0, 1]')
    if alpha == 0:
        return None
    if isinstance(dataset, Subset):
        base, indices = dataset.dataset, dataset.indices
    else:
        base, indices = dataset, range(len(dataset))
    signers = [base.rows[i % len(base.rows)]['signer'] for i in indices]
    counts = Counter(signers)
    weights = [counts[s] ** (-alpha) for s in signers]
    return WeightedRandomSampler(weights, len(dataset), replacement=True,
                                 generator=torch.Generator().manual_seed(seed))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default=None)
    parser.add_argument('--init-encoder')
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--seed',type=int,default=20261220)
    parser.add_argument('--no-aug',action='store_true')
    parser.add_argument('--alpha',type=float,default=0.,
                        help='Signer balancing: 0 shuffles once, 1 samples signers uniformly')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--model',choices=tuple(MODELS)+tuple(E_MODELS)+tuple(os.environ[k] for k in ('SLOVO_F','SLOVO_G') if os.getenv(k)),default='cnn')
    parser.add_argument('--dynamic',action='store_true')
    parser.add_argument('--geometry',action='store_true')
    parser.add_argument('--smoothing',type=float,default=0.)
    parser.add_argument('--dropout',type=float)
    parser.add_argument('--weight-decay',type=float,default=.001)
    parser.add_argument('--cosine',action='store_true')
    parser.add_argument('--warmup',type=int,default=0)
    parser.add_argument('--relations',action='store_true',help='Add hand-hand and hand-nose distances to geometry')
    args=parser.parse_args()
    if args.relations and not args.geometry: parser.error('--relations requires --geometry')
    if args.dynamic and args.no_aug: parser.error('dynamic needs augmentation')
    if not 0<=args.warmup<args.epochs or not 0<=args.smoothing<1 or args.weight_decay<0: parser.error('invalid regularization')
    if args.dropout is not None and not 0<=args.dropout<1: parser.error('invalid dropout')
    if min(args.epochs,args.batch,args.threads)<1 or args.lr<=0: parser.error('invalid settings')
    if not 0 <= args.alpha <= 1: parser.error('--alpha must be in [0, 1]')
    if SERIES_D: args.series_d=SERIES_D
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cfg,digest=config()
    labels=cfg['labels']
    train=Sequences('train',not args.no_aug,args.dynamic,args.seed)
    source=train
    args.augmentation=AUGMENTATION if not args.no_aug else 'none'
    if os.getenv('SLOVO_RT'):
        args.rt=os.environ['SLOVO_RT']
        args.augmentation+=' / '+args.rt
        from training.rt_aux import CONFIG,TEMPERATURE
        if args.rt in CONFIG:
            args.lambda_cr,args.lambda_mr=CONFIG[args.rt]
            args.temperature=TEMPERATURE
    args.aspect_digest=getattr(train,'aspect_digest',None)
    val=Sequences('val')
    counts=torch.bincount(torch.tensor([r['target'] for r in train.rows]),minlength=len(labels))
    weights=counts.float().rsqrt().to(args.device)
    if args.smoke:
        train=Subset(train,[i*len(train.rows)+j for i in range(len(train.data)) for j in range(32)])
        val=Subset(val,range(64))
    args.run=args.run or args.model+'01'
    path=DATA/'runs'/args.run
    path.mkdir(parents=True,exist_ok=False)
    (path/'settings.json').write_text(json.dumps(vars(args),indent=2))
    model=build_model(args.model,len(labels),args.geometry,args.dropout,args.relations).to(args.device)
    if args.init_encoder:
        checkpoint = torch.load(args.init_encoder,weights_only=True,map_location='cpu')
        if (checkpoint['digest']!=digest or checkpoint['pilot']!=args.smoke or
            args.model!='tcn' or not args.geometry or not args.relations or SERIES_D!='D6'):
            raise ValueError('Incompatible SSL checkpoint')
        expected = {k for k in model.state_dict() if not k.startswith('model.head.')}
        if set(checkpoint['encoder'])!=expected:
            raise ValueError('Unexpected SSL keys')
        model.load_state_dict(checkpoint['encoder'],strict=False)
        print('Loaded encoder',checkpoint['mode'],checkpoint['epoch'],flush=True)
    env=dict(python=platform.python_version(),os=platform.platform(),torch=torch.__version__,
             numpy=np.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
             device=torch.cuda.get_device_name() if args.device.startswith('cuda') else 'cpu',
             parameters=sum(p.numel() for p in model.parameters()),data_sha256=digest)
    (path/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf8')
    paired=None
    params=list(model.parameters())
    if hasattr(args,'lambda_cr'):
        from training.rt_aux import PairedLoss
        paired=PairedLoss(args.rt).to(args.device)
        params.extend(paired.parameters())
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=args.weight_decay)
    sampler=signer_sampler(train,args.alpha,args.seed)
    train_loader=DataLoader(train,args.batch,shuffle=sampler is None,sampler=sampler,collate_fn=collate,
                            generator=torch.Generator().manual_seed(args.seed))
    val_loader=DataLoader(val,args.batch,collate_fn=collate)
    print(path,len(train),len(val),len(labels),args,flush=True)
    best,wait=-1,0
    with SummaryWriter(str(path)) as writer:
        for step in range(1,2 if args.smoke else args.epochs+1):
            source.set_epoch(step-1)
            if step<=args.warmup:
                opt.param_groups[0]['lr']=args.lr*step/args.warmup
            elif args.cosine:
                import math
                phase=(step-args.warmup-1)/(args.epochs-args.warmup)
                opt.param_groups[0]['lr']=args.lr*(1+math.cos(math.pi*phase))/2
            start=time.monotonic()
            tr,_=epoch(model,train_loader,labels,args.device,weights,opt,args.smoothing,paired=paired)
            if getattr(source,'damage',None):
                for key in ('one','empty','frames'):
                    tr['damage_'+key]=source.damage_counts[key]
                tr['damage_rate']=(tr['damage_one']+tr['damage_empty'])/tr['samples']
            tr['alpha']=args.alpha
            tr['lr']=opt.param_groups[0]['lr']
            log(writer,'train',step,tr)
            v,details=epoch(model,val_loader,labels,args.device,weights)
            v['epoch_seconds']=time.monotonic()-start
            log(writer,'val',step,v)
            with (path/'history.jsonl').open('a',encoding='utf-8') as history:
                print(json.dumps(dict(epoch=step,train=tr,val=v)),file=history)
            score=v['macro_f1']
            state=dict(relations=args.relations,geometry=args.geometry,alpha=args.alpha,model_name=args.model,model=model.state_dict(),labels=labels,weights=weights,epoch=step,
                       digest=digest,smoke=args.smoke,macro_f1=float(score))
            temp=path/'temp.pt'
            torch.save(state,temp)
            temp.replace(path/'last.pt')
            if score>best:
                best,wait=score,0
                best_epoch,best_metrics=step,v.copy()
                torch.save(state,temp)
                temp.replace(path/'best.pt')
                (path/'best_val.json').write_text(json.dumps(details,ensure_ascii=False), encoding='utf-8')
            else:
                wait+=1
                if wait>=7: break
    result=dict(digest=digest,best_epoch=best_epoch,epochs_run=step,best_val=best_metrics)
    marker=path/'completed.tmp'
    marker.write_text(json.dumps(result,indent=2),encoding='utf-8')
    marker.replace(path/'completed.json')
    print('Best val macro F1',best,flush=True)

if __name__=='__main__': main()
