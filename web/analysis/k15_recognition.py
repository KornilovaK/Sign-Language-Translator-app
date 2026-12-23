"""Small temporal classifier on eight bins of paired world coordinates."""
import json
import torch
from torch import nn
import numpy as np
from sklearn.metrics import f1_score
from analysis.k_probe import K
from analysis.k15_data import D


def classifier():
    return nn.Sequential(nn.Conv1d(126,160,1),nn.BatchNorm1d(160),nn.SiLU(),
        nn.Conv1d(160,192,3,padding=1),nn.BatchNorm1d(192),nn.SiLU(),nn.Dropout(.25),
        nn.Conv1d(192,192,3,padding=1),nn.BatchNorm1d(192),nn.SiLU(),
        nn.AdaptiveAvgPool1d(2),nn.Flatten(),nn.Dropout(.35),nn.Linear(384,999))


def encode(sums,counts):
    x=sums/counts.clip(1)[:,:,None,None,None]/30
    return torch.tensor(x.reshape(len(x),8,-1).transpose(0,2,1),dtype=torch.float32)


def score(y,p):
    return dict(macro=100*f1_score(y,p,labels=np.arange(999),average='macro',zero_division=0),
                top1=100*np.mean(y==p))


def train():
    torch.manual_seed(81)
    z=dict(np.load(K/'probe.npz'))
    x=encode(z['sums'],z['counts'])
    y=torch.tensor(z['y']).long()
    a=np.flatnonzero(~z['val'])
    b=np.flatnonzero(z['val'])
    model=classifier()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24)
    best=-1
    history=[]
    for epoch in range(24):
        model.train()
        for j in torch.randperm(len(a)).split(192):
            ix=a[j.numpy()]
            sample=x[ix]
            # Random hand-bin dropout for robustness to missing detections.
            keep=torch.rand(len(ix),2,8)>.035
            sample=sample*keep.repeat_interleave(63,1)
            loss=nn.functional.cross_entropy(model(sample),y[ix],label_smoothing=.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            pred=torch.cat([model(t) for t in x[b].split(256)]).argmax(1).numpy()
        row=score(z['y'][b],pred)
        history.append(row)
        print(epoch+1,row,flush=True)
        if row['macro']>best:
            torch.save(model.state_dict(),D/'classifier.pt')
            best=row['macro']
    (D/'history.json').write_text(json.dumps(history,indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    train()
