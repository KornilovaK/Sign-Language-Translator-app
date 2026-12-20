"""Train and select on validation only."""
import argparse
from collections import Counter
import json
import time
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from architectures.slovo_models import MODELS
from training.slovo_runtime import Sequences, collate, config, epoch, log
from preprocessing.slovo_data import DATA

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
    parser.add_argument('--model',choices=MODELS,default='cnn')
    args=parser.parse_args()
    if min(args.epochs,args.batch,args.threads)<1 or args.lr<=0: parser.error('invalid settings')
    if not 0 <= args.alpha <= 1: parser.error('--alpha must be in [0, 1]')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cfg,digest=config()
    labels=cfg['labels']
    train=Sequences('train',not args.no_aug)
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
    model=MODELS[args.model](len(labels)).to(args.device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.001)
    sampler=signer_sampler(train,args.alpha,args.seed)
    train_loader=DataLoader(train,args.batch,shuffle=sampler is None,sampler=sampler,collate_fn=collate)
    val_loader=DataLoader(val,args.batch,collate_fn=collate)
    print(path,len(train),len(val),len(labels),args,flush=True)
    best,wait=-1,0
    with SummaryWriter(str(path)) as writer:
        for step in range(1,2 if args.smoke else args.epochs+1):
            start=time.monotonic()
            tr,_=epoch(model,train_loader,labels,args.device,weights,opt)
            tr['alpha']=args.alpha
            tr['lr']=opt.param_groups[0]['lr']
            log(writer,'train',step,tr)
            v,details=epoch(model,val_loader,labels,args.device,weights)
            v['epoch_seconds']=time.monotonic()-start
            log(writer,'val',step,v)
            with (path/'history.jsonl').open('a',encoding='utf-8') as history:
                print(json.dumps(dict(epoch=step,train=tr,val=v)),file=history)
            score=v['macro_f1']
            state=dict(alpha=args.alpha,model_name=args.model,model=model.state_dict(),labels=labels,weights=weights,epoch=step,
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
