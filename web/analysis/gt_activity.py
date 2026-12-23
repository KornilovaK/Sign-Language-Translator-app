"""Characterize supervision coverage on unaugmented train clips only."""
import torch
import numpy as np
import json
from architectures.gt import interaction
from preprocessing.slovo_data import DATA
from torch.nn.utils.rnn import pad_sequence


def main():
    torch.set_num_threads(2)
    root=DATA/'series-d'
    rows=json.loads((root/'train.json').read_bytes())
    f,w,m=[np.load(root/f'train_{name}.npy',mmap_mode='r') for name in ('fused','world','flags')]
    offsets=np.load(root/'train_offsets.npy')
    stats=np.load(root/'stats.npz')
    mean,std=[torch.from_numpy(stats[k]) for k in ('mean','std')]
    totals={}
    for start in range(0,len(rows),96):
        batch=[]
        for j in range(start,min(start+96,len(rows))):
            if rows[j]['label']=='no_event':continue
            sl=slice(*offsets[j:j+2])
            batch.append(torch.from_numpy(np.concatenate([f[sl],20*w[sl],m[sl,:2]==1],1)))
        if not batch:continue
        x=pad_sequence(batch,batch_first=True)
        for name,(score,mask) in interaction(x,torch.tensor(list(map(len,batch))),mean,std).items():
            a=totals.setdefault(name,np.zeros(6,int))
            a+=np.array([len(batch),mask.flatten(1).any(1).sum().item(),mask.numel(),mask.sum().item(),
                         (mask&(score>=.5)).sum().item(),(mask&(score<.5)).sum().item()])
    print('clips covered_clips bins covered_bins positive negative')
    for name,a in totals.items():print(name,a)
if __name__=='__main__':main()
