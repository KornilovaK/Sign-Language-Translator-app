"""Independent evaluation of a frozen checkpoint."""
import argparse
import json
import torch
from torch.utils.data import DataLoader,Subset
from torch.utils.tensorboard import SummaryWriter
from training.variants import build_model
from training.slovo_runtime import Sequences, collate, config, epoch, log
from preprocessing.slovo_data import DATA

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--check-val',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(2)
    path=DATA/'runs'/args.run
    cfg,digest=config()
    state=torch.load(path/'best.pt',map_location=args.device,weights_only=True)
    if state['digest']!=digest or state['labels']!=cfg['labels']: raise ValueError('Different dataset')
    if state['smoke'] and not args.check_val: raise ValueError('Smoke checkpoint cannot score test')
    part='val' if args.check_val else 'test'
    ds=Sequences(part)
    if state['smoke']: ds=Subset(ds,range(64))
    model=build_model(state.get('model_name','cnn'),len(state['labels']),state.get('geometry',False),relations=state.get('relations',False)).to(args.device)
    model.load_state_dict(state['model'])
    metrics,details=epoch(model,DataLoader(ds,32,collate_fn=collate),state['labels'],args.device,state['weights'])
    tag='val_replay' if args.check_val else 'test'
    with SummaryWriter(str(path)) as writer: log(writer,tag,state['epoch'],metrics)
    (path/f'{tag}.json').write_text(json.dumps(dict(metrics=metrics,**details),ensure_ascii=False), encoding='utf-8')

if __name__=='__main__': main()
