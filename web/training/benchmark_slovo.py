"""Time real train steps without writing weights or reading validation/test."""
import argparse
import time
import torch
from torch.utils.data import DataLoader
from architectures.slovo_models import MODELS
from training.slovo_runtime import Sequences, collate, config, epoch

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--model',choices=MODELS,default='cnn')
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261220)
    if args.device=='cuda':
        print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda)
    labels=config()[0]['labels']
    ds=Sequences('train',True)
    weights=torch.bincount(torch.tensor([r['target'] for r in ds.rows])).float().rsqrt().to(args.device)
    model=MODELS[args.model](len(labels)).to(args.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    indices=torch.randperm(len(ds))[:4096+args.batch*8].tolist()
    for sample in (indices[:8*args.batch],indices[8*args.batch:]):
        loader=DataLoader(ds,args.batch,sampler=sample,collate_fn=collate)
        if args.device=='cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        epoch(model,loader,labels,args.device,weights,opt)
        if args.device=='cuda': torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
    print(f'{args.device} batch={args.batch} {len(sample)/elapsed:.1f} clips/s, train only ~{len(ds)*elapsed/len(sample):.1f} s/epoch')
    if args.device=='cuda': print('peak allocated MiB',round(torch.cuda.max_memory_allocated()/2**20))

if __name__=='__main__': main()
