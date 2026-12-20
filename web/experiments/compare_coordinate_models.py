"""Compare representations on an identical, person-disjoint 12-gloss subset.

Training from scratch, no old Android label mapping. No frame deletion: sample 20
positions over the full clip timeline, keeping missing-hand masks. Normalization
statistics and fitting use train only. Select checkpoints by validation loss.
The existing test was used in prior experiments: not a pristine final benchmark.
"""
import copy, hashlib, json, random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/slovo-extended'; OUT=DATA/'coordinate-comparison'
OUT.mkdir(exist_ok=True)
SEEDS=[37,71,113]; MAX_EPOCH=160; PATIENCE=25; BATCH=16
CONFIGS=[('world','world',False),('image','image',False),('image_shift','image',True),('combined','combined',False),('combined_shift','combined',True)]
rows=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))['samples']
labels=sorted({r['label'] for r in rows});mapping={label:i for i,label in enumerate(labels)}
assert len(labels)==12 and len(rows)==240
signers={s:{r['signer_id'] for r in rows if r['split']==s} for s in ('train','val','test')}
assert not(signers['train']&signers['val'] or signers['train']&signers['test'] or signers['val']&signers['test'])
by_split={s:[] for s in signers}
for r in rows:
    path=DATA/'paired-features'/f'{r["video_id"]}.npz'
    with np.load(path,allow_pickle=False) as d:
        w=d['world_xyz'].astype('float32');i=d['image_xyz'].astype('float32');mask=d['present'].astype(bool)
        if w.shape!=i.shape or w.shape[1:]!=(2,21,3) or mask.shape!=w.shape[:2] or not bool(d['mirrored']):raise ValueError(f'bad input {path}')
        if not np.isfinite(w).all() or not np.isfinite(i).all():raise ValueError('nonfinite')
        idx=np.rint(np.linspace(0,len(w)-1,20)).astype(int)
        by_split[r['split']].append((w[idx],i[idx],mask[idx],mapping[r['label']],r['video_id']))

def pack(split):
    x=by_split[split]
    return tuple(np.stack([r[j] for r in x]) if j<3 else np.array([r[j] for r in x]) for j in range(5))
arrays={s:pack(s) for s in by_split}
assert all(set(a[4]).isdisjoint(set(b[4])) for a,b in [(arrays['train'],arrays['val']),(arrays['train'],arrays['test']),(arrays['val'],arrays['test'])])

def stats(v,mask):
    # Coordinate-specific train-only statistics calculated over detected samples.
    m=mask[:,:,:,None,None];count=m.sum(axis=(0,1),keepdims=True)
    if np.any(count==0):raise ValueError('hand not represented in train')
    mean=(v*m).sum(axis=(0,1),keepdims=True)/count
    var=(((v-mean)*m)**2).sum(axis=(0,1),keepdims=True)/count
    return mean.astype('float32'),np.maximum(np.sqrt(var),1e-3).astype('float32')
wmean,wstd=stats(arrays['train'][0],arrays['train'][2]); imean,istd=stats(arrays['train'][1],arrays['train'][2])

def features(w,i,mask,kind,shift=None):
    # A single global (dx,dy) per example applies equally to both hands and all
    # timesteps, only where present; it cannot alter physical hand geometry.
    i=i.copy()
    if shift is not None:
        for axis in (0,1): i[:,:,:,:,axis] += shift[:,axis,None,None,None]*mask[:,:,:,None]
    m=mask[:,:,:,None,None]
    parts=[]
    if kind in ('world','combined'):parts.append((((w-wmean)/wstd)*m).reshape(len(w),20,126))
    if kind in ('image','combined'):parts.append((((i-imean)/istd)*m).reshape(len(w),20,126))
    parts.append(mask.astype('float32').reshape(len(w),20,2))
    return np.concatenate(parts,axis=2).astype('float32')

# Validate augmentation constraints, including missing-hand zeros.
w,i,m,_,_=arrays['train'];shift=np.full((len(w),2),0.08,dtype='float32')
a=features(w,i,m,'image',None);b=features(w,i,m,'image',shift)
assert np.array_equal(a[:,:,-2:],b[:,:,-2:])
assert np.all((b[:,:,:126].reshape(len(w),20,2,21,3)*(~m)[:,:,:,None,None])==0)
assert np.allclose(features(w,i,m,'world',shift),features(w,i,m,'world',None))

class Net(nn.Module):
    def __init__(self,n):
        super().__init__();self.net=nn.Sequential(nn.Conv1d(n,64,3),nn.ReLU(),nn.Conv1d(64,64,3),nn.ReLU(),nn.Dropout(.3),nn.MaxPool1d(2),nn.Flatten(),nn.Linear(512,100),nn.ReLU(),nn.Linear(100,len(labels)))
    def forward(self,x):return self.net(x.transpose(1,2))

def metrics(logits,y):
    p=logits.argmax(1); k=len(labels);conf=np.zeros((k,k),int)
    for t,pred in zip(y,p):conf[t,pred]+=1
    tp=np.diag(conf);denom=conf.sum(1)+conf.sum(0)
    f1=np.divide(2*tp,denom,out=np.zeros(k,float),where=denom!=0)
    recall=np.divide(tp,conf.sum(1),out=np.zeros(k,float),where=conf.sum(1)!=0)
    return {'n':len(y),'correct':int((p==y).sum()),'accuracy':float((p==y).mean()),'macro_f1':float(f1.mean()),
            'macro_recall':float(recall.mean()),'per_class':{labels[j]:{'n':int(conf[j].sum()),'correct':int(tp[j]),'recall':float(recall[j]),'f1':float(f1[j])} for j in range(k)},'confusion':conf.tolist()}

def run(name,kind,augment,seed):
    torch.manual_seed(seed);random.seed(seed);rng=np.random.default_rng(seed);torch.set_num_threads(2)
    train=arrays['train'];val=arrays['val'];test=arrays['test']
    validx=torch.from_numpy(features(val[0],val[1],val[2],kind));vy=torch.from_numpy(val[3]).long()
    n=validx.shape[2];model=Net(n);opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.001)
    criterion=nn.CrossEntropyLoss();best_loss=float('inf');best=None;wait=0
    for epoch in range(1,MAX_EPOCH+1):
        model.train();order=rng.permutation(len(train[3]))
        for start in range(0,len(order),BATCH):
            idx=order[start:start+BATCH]
            shifts=rng.uniform(-.08,.08,size=(len(idx),2)).astype('float32') if augment else None
            xb=torch.from_numpy(features(train[0][idx],train[1][idx],train[2][idx],kind,shifts));yb=torch.from_numpy(train[3][idx]).long()
            opt.zero_grad();loss=criterion(model(xb),yb);loss.backward();opt.step()
        model.eval()
        with torch.no_grad():v=float(criterion(model(validx),vy))
        if v < best_loss-1e-5:best_loss=v;best=(epoch,copy.deepcopy(model.state_dict()));wait=0
        else:wait+=1
        if wait>=PATIENCE:break
    model.load_state_dict(best[1]);model.eval()
    evals={}
    for s in ('val','test'):
        d=arrays[s];x=torch.from_numpy(features(d[0],d[1],d[2],kind));
        with torch.no_grad():pred=model(x).numpy()
        evals[s]=metrics(pred,d[3]);evals[s]['prediction_by_video']={video:int(pred[j].argmax()) for j,video in enumerate(d[4])}
    state={'state_dict':best[1],'model':name,'seed':seed,'labels':labels,'best_epoch':best[0],
           'world_mean':torch.from_numpy(wmean),'world_std':torch.from_numpy(wstd),'image_mean':torch.from_numpy(imean),'image_std':torch.from_numpy(istd),
           'window':'20 evenly spaced indices of full clip timeline; zero masked missing hands','deployment_ready':False}
    torch.save(state,ROOT/f'models/compare-{name}-seed{seed}.pt')
    return {'config':name,'kind':kind,'translation_augmentation':augment,'seed':seed,'input_dim':n,
            'parameters':sum(x.numel() for x in model.parameters()),'best_epoch':best[0],'epochs_run':epoch,'val_loss':best_loss,**evals}


def main():
    runs=[]
    for name,kind,aug in CONFIGS:
        for seed in SEEDS:
            result=run(name,kind,aug,seed);runs.append(result)
            print(f"{name} seed={seed} epoch={result['best_epoch']} val={result['val']['correct']}/{result['val']['n']} test={result['test']['correct']}/{result['test']['n']} macroF1={result['test']['macro_f1']:.3f}",flush=True)
    report={'protocol':{'task':'12 Slovo glosses, learned from scratch, no Android mapping','test':'signer-disjoint within extended dataset; partly examined in earlier experiments, no independence guaranteed vs original private data',
       'sampling':'20 equally spaced indices over full video; zero missing-hand coordinates retained; 2 explicit masks',
       'stats':'train-only per coordinate, mean/std over present hands','augmentation':'training only: same random dx/dy in [-0.08,+0.08] of frame per clip on both hands; no clipping; world unchanged',
       'selection':'validation loss, early stopping; test never used for tuning in this comparison','seeds':SEEDS,
       'architecture':'same temporal CNN; combined input has more parameters','labels':labels,'size':{s:len(arrays[s][3]) for s in arrays},'signers':{s:len(signers[s]) for s in signers}},'runs':runs}
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


if __name__ == "__main__":
    main()
