"""Train and select on validation only."""
import argparse
import json
import time
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from architectures.slovo_models import MODELS
from training.slovo_runtime import Sequences, collate, config, epoch, log
from preprocessing.slovo_data import DATA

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
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--model',choices=MODELS,default='cnn')
    args=parser.parse_args()
    if min(args.epochs,args.batch,args.threads)<1 or args.lr<=0: parser.error('invalid settings')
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
    train_loader=DataLoader(train,args.batch,shuffle=True,collate_fn=collate)
    val_loader=DataLoader(val,args.batch,collate_fn=collate)
    print(path,len(train),len(val),len(labels),args,flush=True)
    best,wait=-1,0
    with SummaryWriter(str(path)) as writer:
        for step in range(1,2 if args.smoke else args.epochs+1):
            start=time.monotonic()
            tr,_=epoch(model,train_loader,labels,args.device,weights,opt)
            tr['lr']=opt.param_groups[0]['lr']
            log(writer,'train',step,tr)
            v,details=epoch(model,val_loader,labels,args.device,weights)
            v['epoch_seconds']=time.monotonic()-start
            log(writer,'val',step,v)
            score=v['macro_f1']
            state=dict(model_name=args.model,model=model.state_dict(),labels=labels,weights=weights,epoch=step,
                       digest=digest,smoke=args.smoke,macro_f1=float(score))
            temp=path/'temp.pt'
            torch.save(state,temp)
            temp.replace(path/'last.pt')
            if score>best:
                best,wait=score,0
                torch.save(state,temp)
                temp.replace(path/'best.pt')
                (path/'best_val.json').write_text(json.dumps(details,ensure_ascii=False), encoding='utf-8')
            else:
                wait+=1
                if wait>=7: break
    print('Best val macro F1',best,flush=True)

if __name__=='__main__': main()
