import os
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from preprocessing.slovo_data import DATA, OUT, SERIES_D

SERIES_F = os.environ.get('SLOVO_F','')

REPAIR_DIR = DATA/('series-h' if SERIES_F.startswith('H') else 'series-f')

def config():
    raw=(OUT/'config.json').read_bytes()
    extra = b''
    if os.getenv('SLOVO_RT'):
        extra=(DATA/'series-rt/profile.json').read_bytes()+os.environ['SLOVO_RT'].encode()+b'-v1'
    if SERIES_F:
        if SERIES_D!='D6':
            raise ValueError('F requires D6')
        extra = (REPAIR_DIR/'config.json').read_bytes()+SERIES_F.encode()
    if os.getenv("SLOVO_G"):
        extra = os.environ["SLOVO_G"].encode()
    return json.loads(raw), hashlib.sha256(raw+SERIES_D.encode()+extra).hexdigest()

class Sequences(Dataset):
    def __init__(self,part,aug=False,dynamic=False,seed=20261220):
        self.dynamic=dynamic and part=='train' and aug
        self.seed=seed
        self.set_epoch(0)
        cfg,_=config()
        def path(name):
            p=OUT/name
            with p.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=cfg['hashes'][name]:
                    raise ValueError(f'Changed data: {name}')
            return p
        self.rows=json.loads(path(part+'.json').read_text(encoding='utf-8'))
        copies=cfg['copies'] if aug and part=='train' else 0
        if SERIES_D:
            if cfg.get('series')!='D-v1':
                raise ValueError('Expected series D data')
            self.fused,self.world,self.flags = [
                np.load(path(part+'_'+name+'.npy'),mmap_mode='r') for name in ('fused','world','flags')]
            for row in self.rows:
                if SERIES_D!='D0':
                    row['hand_frames']=row['new_frames' if SERIES_D=='D1' else 'fusion_frames']
        if copies:
            ratios=OUT/'train_aspects.json'
            if not ratios.exists():
                raise FileNotFoundError("Run python -m preprocessing.train_aspects on the source dataset and export again")
            raw=ratios.read_bytes()
            self.aspect_digest=hashlib.sha256(raw).hexdigest()
            lookup=json.loads(raw)
            self.aspects=[lookup[r['video_id']] for r in self.rows]
        if copies or SERIES_D:
            with np.load(path('stats.npz')) as stats:
                self.mean,self.std=stats['mean'],stats['std']
        x=np.load(path(part+'.npy'),mmap_mode='r')
        off=np.load(path(part+'_offsets.npy'))
        assert len(off)==len(self.rows)+1 and off[-1]==len(x)
        if SERIES_F:
            from training.series_f import Repairs
            self.repairs = Repairs(REPAIR_DIR,part)
        self.damage=None
        if copies and os.getenv('SLOVO_RT'):
            from training.rt_damage import Damage
            if SERIES_D!='D6' or SERIES_F:
                raise ValueError('RT requires unmodified D6')
            profile=json.loads((DATA/'series-rt/profile.json').read_bytes())
            self.damage=Damage(os.environ['SLOVO_RT'],profile,self.mean,self.std)
        self.data=[(x,off)]*(1+copies)

    def set_epoch(self, epoch):
        self.damage_epoch=epoch
        self.damage_counts=defaultdict(int)
        self.epoch=epoch if self.dynamic else 0

    def __len__(self):
        return len(self.rows)*len(self.data)

    def __getitem__(self,i):
        k,j=divmod(i,len(self.rows))
        x,off=self.data[k]
        sl=slice(off[j],off[j+1])
        if SERIES_D:
            from training.series_d import render
            clip=torch.from_numpy(render(SERIES_D,x[sl],self.fused[sl],self.world[sl],self.flags[sl],self.mean,self.std))
        else:
            clip=torch.from_numpy(x[sl].copy())
        if SERIES_F:
            clip = torch.from_numpy(self.repairs.append(clip.numpy(),sl.start,sl.stop))
        if k:
            from training.variants import augment
            rng=np.random.default_rng([self.seed,j,k,self.epoch])
            clip=augment(clip,self.mean,self.std,rng,self.aspects[j])
            if self.damage and self.rows[j]['label']!='no_event':
                gen=np.random.default_rng([self.seed,j,k,self.damage_epoch,712])
                from training.rt_damage import PAIRED
                clean=clip.clone() if self.damage.arm in PAIRED else None
                event=self.damage(clip,gen)
                if event:
                    kind,n=event
                    self.damage_counts[kind]+=1
                    self.damage_counts['frames']+=n
                    if clean is not None:
                        return clip,dict(self.rows[j],_clean=clean)
        return clip,self.rows[j]

def collate(batch):
    xs,rows=zip(*batch)
    return pad_sequence(xs,batch_first=True),torch.tensor(list(map(len,xs))),torch.tensor([r['target'] for r in rows]),rows

def epoch(model,loader,labels,device,weights,optimizer=None,smoothing=0.,paired=None):
    train=optimizer is not None
    model.train(train)
    y,guess,correct5,people,missing=[],[],[],[],[]
    unique_clips=set()
    ids=[]
    aux_totals=defaultdict(float)
    loss_sum=weighted=denom=0.
    for x,l,t,rows in loader:
        x,t=x.to(device),t.to(device)
        with torch.set_grad_enabled(train):
            aux = {}
            pair_losses={}
            if train and paired is not None:
                z,pair_losses=paired(model,x,l.to(device),rows)
            elif hasattr(model,'supervised'):
                z,aux = model.supervised(x,l.to(device),t)
            else:
                z=model(x,l.to(device))
            losses=torch.nn.functional.cross_entropy(z,t,reduction='none')
            w=weights[t]
            objective=(losses*w).sum()/w.sum()
            if train and smoothing:
                objective=torch.nn.functional.cross_entropy(z,t,weight=weights,label_smoothing=smoothing)
            if aux:
                for task,value in aux.items():
                    aux_totals['aux_'+task] += value.detach()*len(t)
                if train:
                    other = [v for k,v in aux.items() if k!='logos']
                    if other:
                        objective = objective + .3*sum(other)/len(other)
                    if 'logos' in aux:
                        objective = objective + .1*aux['logos']
            if paired is not None and train:
                objective=objective+paired.penalty(pair_losses)
                for key,value in pair_losses.items():
                    aux_totals['aux_'+key]+=value.detach()*len(t)
                aux_totals['total_objective']+=objective.detach()*len(t)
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
        if not train:
            ids.extend(r['video_id'] for r in rows)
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
    metrics.update({k:v.item()/len(y) for k,v in aux_totals.items()})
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
    if not train:
        details['predictions']=[dict(video_id=uid, signer=person, target=int(a), prediction=int(b),
                                     top5=bool(hit)) for uid,person,a,b,hit in zip(ids,people,y,g,correct5)]
    return metrics,details

def log(writer,part,step,metrics):
    print(step,part,' '.join(f'{k}={v:.5g}' for k,v in metrics.items()),flush=True)
    for k,v in metrics.items(): writer.add_scalar(f'{part}/{k}',v,step)
    writer.flush()
