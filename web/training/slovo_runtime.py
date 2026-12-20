import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from preprocessing.slovo_data import OUT

def config():
    raw=(OUT/'config.json').read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()

class Sequences(Dataset):
    def __init__(self,part,aug=False,dynamic=False,seed=20261220):
        self.dynamic=dynamic and part=='train' and aug
        if self.dynamic:
            self.rng=np.random.default_rng(seed)
            with np.load(OUT/'stats.npz') as stats:
                self.mean,self.std=stats['mean'],stats['std']
        cfg,_=config()
        def path(name):
            p=OUT/name
            with p.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=cfg['hashes'][name]:
                    raise ValueError(f'Changed data: {name}')
            return p
        self.rows=json.loads(path(part+'.json').read_text(encoding='utf-8'))
        names=[part]
        if aug and part=='train':
            if self.dynamic:
                names.extend(['train']*cfg['copies'])
            else:
                names.extend(f'train_aug{i+1}' for i in range(cfg['copies']))
        self.data=[]
        for name in names:
            if self.dynamic and self.data:
                self.data.append(self.data[0])
                continue
            x=np.load(path(name+'.npy'),mmap_mode='r')
            off=np.load(path(name+'_offsets.npy'))
            assert len(off)==len(self.rows)+1 and off[-1]==len(x)
            self.data.append((x,off))

    def __len__(self):
        return len(self.rows)*len(self.data)

    def __getitem__(self,i):
        k,j=divmod(i,len(self.rows))
        x,off=self.data[k]
        clip=torch.from_numpy(x[off[j]:off[j+1]].copy())
        if self.dynamic and k:
            from training.variants import augment
            clip=augment(clip,self.mean,self.std,self.rng)
        return clip,self.rows[j]

def collate(batch):
    xs,rows=zip(*batch)
    return pad_sequence(xs,batch_first=True),torch.tensor(list(map(len,xs))),torch.tensor([r['target'] for r in rows]),rows

def epoch(model,loader,labels,device,weights,optimizer=None,smoothing=0.):
    train=optimizer is not None
    model.train(train)
    y,guess,correct5,people,missing=[],[],[],[],[]
    unique_clips=set()
    loss_sum=weighted=denom=0.
    for x,l,t,rows in loader:
        x,t=x.to(device),t.to(device)
        with torch.set_grad_enabled(train):
            z=model(x,l.to(device))
            losses=torch.nn.functional.cross_entropy(z,t,reduction='none')
            w=weights[t]
            objective=(losses*w).sum()/w.sum()
            if train and smoothing:
                objective=torch.nn.functional.cross_entropy(z,t,weight=weights,label_smoothing=smoothing)
            if not torch.isfinite(objective): raise ValueError('nonfinite loss')
            if train:
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                optimizer.step()
        loss_sum+=losses.detach().sum().item()
        weighted+=objective.detach().item()*w.sum().item()
        denom+=w.sum().item()
        y.extend(t.tolist())
        guess.extend(z.argmax(1).tolist())
        correct5.extend((z.topk(5,1).indices==t[:,None]).any(1).tolist())
        if train:
            unique_clips.update(r['video_id'] for r in rows)
        people.extend(r['signer'] for r in rows)
        missing.extend(r['hand_frames']==0 for r in rows)
    y,g=np.array(y),np.array(guess)
    good=y==g
    n=len(labels)
    support,pred,tp=[np.bincount(a,minlength=n) for a in (y,g,y[good])]
    precision=tp/np.maximum(pred,1)
    recall=tp/np.maximum(support,1)
    f1=2*tp/np.maximum(support+pred,1)
    bg=labels.index('no_event')
    active=support>0
    signs=active.copy()
    signs[bg]=False
    per_person=defaultdict(list)
    for s,ok in zip(people,good): per_person[s].append(ok)
    metrics=dict(loss=loss_sum/len(y),weighted_loss=weighted/denom,top1=good.mean(),
        top5=np.mean(correct5),macro_precision=precision[active].mean(),
        macro_recall=recall[active].mean(),macro_f1=f1[active].mean(),
        weighted_f1=np.average(f1,weights=support),signer_mean_top1=np.mean([np.mean(v) for v in per_person.values()]),
        no_event_precision=precision[bg],no_event_recall=recall[bg],no_event_f1=f1[bg],
        classes=int(active.sum()),samples=len(y))
    if train:
        metrics['unique_clips']=len(unique_clips)
        metrics['unique_signers']=len(per_person)
        metrics['max_signer_share']=max(map(len, per_person.values()))/len(y)
    if signs.any(): metrics['gesture_macro_f1']=f1[signs].mean()
    if support[bg]: metrics['false_trigger_rate']=1-recall[bg]
    for name,mask in [('gesture',y!=bg),('missing_hands',np.array(missing)),('visible',~np.array(missing))]:
        if mask.any(): metrics[name+'_top1']=good[mask].mean()
    details=dict(classes={s:[int(support[i]),precision[i],recall[i],f1[i]] for i,s in enumerate(labels)},
                 signers={s:float(np.mean(v)) for s,v in per_person.items()},
                 confusion=[[int(a),int(b),int(c)] for (a,b),c in zip(*np.unique(np.stack([y,g],1),axis=0,return_counts=True))])
    return metrics,details

def log(writer,part,step,metrics):
    print(step,part,' '.join(f'{k}={v:.5g}' for k,v in metrics.items()),flush=True)
    for k,v in metrics.items(): writer.add_scalar(f'{part}/{k}',v,step)
    writer.flush()
