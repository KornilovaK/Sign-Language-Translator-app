"""Validation-only exploratory comparison of body-relative features and missingness.

All configurations retain timeline and masks. Full mode uses every original frame;
20 mode samples timeline (never filters by hand detection). Interpolation is
bounded, within-clip, and uses future frames; therefore offline only. Evaluation
is validation-only because the old test has already influenced exploration.
"""
import copy,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/slovo-extended';OUT=DATA/'body-missing-comparison';OUT.mkdir(exist_ok=True)
SEEDS=[37,71,113]; EPOCHS=140; PATIENCE=25; BATCH=16
# name, representation, sampling, gap handling, architecture, optimization
CONFIGS=[
 ('world_20','world','20','zero','cnn','base'),
 ('world_full','world','full','zero','cnn','base'),
 ('world_full_interp','world','full','interp','cnn','base'),
 ('body_full','body','full','zero','cnn','base'),
 ('world_body_full','world_body','full','zero','cnn','base'),
 ('world_body_full_interp','world_body','full','interp','cnn','base'),
 ('world_body_residual','world_body','full','zero','residual','base'),
 ('world_body_tuned','world_body','full','zero','residual','tuned'),
 ('world_tuned','world','full','zero','residual','tuned'),
 ('world_body_cnn_tuned','world_body','full','zero','cnn','tuned'),
]
rows=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))['samples'];labels=sorted({r['label'] for r in rows});label_map={s:i for i,s in enumerate(labels)}
assert len(rows)==240 and len(labels)==12
sids={s:{r['signer_id'] for r in rows if r['split']==s} for s in ('train','val','test')}
assert not(sids['train']&sids['val'] or sids['train']&sids['test'] or sids['val']&sids['test'])

# Read only train and validation feature files, never test for model comparison.
def load(r):
    with np.load(DATA/'paired-features'/f'{r["video_id"]}.npz') as d:
        w=d['world_xyz'].astype(np.float32);image=d['image_xyz'].astype(np.float32);mask=d['present'].astype(bool); ts=d['timestamp_ms']
    with np.load(DATA/'pose-features'/f'{r["video_id"]}.npz') as d:
        shoulders=d['shoulders'];vis=d['visibility'];width=int(d['frame_width']);height=int(d['frame_height']);pose_ts=d['timestamp_ms']
    if not np.array_equal(ts,pose_ts) or len(mask)!=len(shoulders):raise ValueError('misaligned frames')
    aspect=width/height
    p=shoulders[:,:,:2].copy();p[:,:,0]*=aspect
    center=p.mean(1);distance=np.linalg.norm(p[:,0]-p[:,1],axis=1)
    pose=np.all(vis>=.5,axis=1) & (distance>=.05) & np.isfinite(distance)
    return {'world':w,'image':image,'hand_mask':mask,'pose_mask':pose,'center':center,'scale':distance,'aspect':aspect,
            'target':label_map[r['label']],'id':r['video_id'],'split':r['split']}
D={s:[load(r) for r in rows if r['split']==s] for s in ('train','val')}

def interpolate(a,mask,max_gap=3):
    a=a.copy(); original=a.copy(); observed=mask.copy(); filled=np.zeros_like(mask)
    for hand in range(2):
        found=np.flatnonzero(mask[:,hand])
        for left,right in zip(found[:-1],found[1:]):
            if 1 < right-left <= max_gap+1:
                for t in range(left+1,right):
                    q=(t-left)/(right-left);a[t,hand]=(1-q)*a[left,hand]+q*a[right,hand];filled[t,hand]=True
    assert not np.any(filled & observed) and np.array_equal(a[mask], original[mask])
    return a,filled

def rep(row,gap):
    w=row['world'].copy();im=row['image'].copy();obs=row['hand_mask'];fill=np.zeros_like(obs)
    if gap=='interp':
        w,fill=interpolate(w,obs);im,fill2=interpolate(im,obs);assert np.array_equal(fill,fill2)
    valid=obs|fill
    pos=im[:,:,:,:2].copy();pos[:,:,:,0]*=row['aspect']
    body=np.zeros_like(pos);bv=valid & row['pose_mask'][:,None]
    for hand in range(2):
        ix=bv[:,hand];body[ix,hand]=(pos[ix,hand]-row['center'][ix,None,:])/row['scale'][ix,None,None]
    return w,body,obs,fill,bv,row['pose_mask']
# Statistics use only originally observed values on TRAIN, independent of val/test.
def stats(field):
    vals=[[],[]]
    for r in D['train']:
        w,b,obs,_,bv,_=rep(r,'zero');v,m=(w,obs) if field=='world' else (b,bv)
        for h in range(2): vals[h].append(v[m[:,h],h])
    means=[];stds=[]
    for h in range(2):
        arr=np.concatenate(vals[h]);assert len(arr)>0
        means.append(arr.mean(0));stds.append(np.maximum(arr.std(0),.001))
    return np.stack(means).astype(np.float32),np.stack(stds).astype(np.float32)
WM,WS=stats('world');BM,BS=stats('body')

def make(row,kind,sampling,gap):
    w,b,obs,fill,bv,pose=rep(row,gap);valid=obs|fill
    # World coordinates and body positions have separate validity masks.
    fields=[]
    if kind in ('world','world_body'):fields.append((((w-WM)/WS)*valid[:,:,None,None]).reshape(len(w),126))
    if kind in ('body','world_body'):fields.append((((b-BM)/BS)*bv[:,:,None,None]).reshape(len(w),84))
    fields.extend([obs.astype(np.float32),fill.astype(np.float32)])
    if kind in ('body','world_body'):fields.extend([bv.astype(np.float32),pose[:,None].astype(np.float32)])
    x=np.concatenate(fields,1).astype(np.float32)
    if sampling=='20':x=x[np.rint(np.linspace(0,len(x)-1,20)).astype(int)]
    return x

# Meaningful functional checks for gap policy, masking and strict timeline.
def self_check():
    a=np.zeros((7,2,21,3),np.float32);m=np.zeros((7,2),bool);m[0,0]=m[3,0]=True;a[0,0]=1;a[3,0]=4
    z,f=interpolate(a,m);assert f[:,0].tolist()==[False,True,True,False,False,False,False] and np.allclose(z[1,0],2) and np.allclose(z[2,0],3)
    assert np.all(z[4:]==0) and not f[:,1].any() and np.array_equal(z[m],a[m])
    r=D['train'][0]; assert len(make(r,'world_body','full','zero'))==len(r['world'])
    assert len(make(r,'world_body','20','zero'))==20
    missing=~r['hand_mask']; W,B,o,filled,bv,_=rep(r,'zero');assert not filled.any() and not np.any(W[missing])
    # A global translation and isotropic image scaling should cancel in body XY.
    q=dict(r); q['image']=r['image'].copy(); scale=1.13; dx=.06; dy=-.04
    q['image'][:,:,:,0]=q['image'][:,:,:,0]*scale+dx
    q['image'][:,:,:,1]=q['image'][:,:,:,1]*scale+dy
    q['center']=r['center']*scale+np.array([dx*r['aspect'],dy]);q['scale']=r['scale']*scale
    _,B2,_,_,bv2,_=rep(q,'zero');assert np.array_equal(bv,bv2) and np.allclose(B[bv],B2[bv],atol=2e-5)
self_check()

class Model(nn.Module):
    def __init__(self,n,arch,drop):
        super().__init__();self.c1=nn.Conv1d(n,64,3);self.c2=nn.Conv1d(64,64,3);self.drop=nn.Dropout(drop);self.arch=arch
        if arch=='residual':self.c3=nn.Conv1d(64,64,3,padding=1)
        self.head=nn.Sequential(nn.Linear(512,100),nn.ReLU(),nn.Linear(100,len(labels)))
    def forward(self,x,lengths):
        x=F.relu(self.c1(x.transpose(1,2)));x=F.relu(self.c2(x))
        if self.arch=='residual':
            valid=(torch.arange(x.shape[-1])[None,None,:] < (lengths-4)[:,None,None]).to(x.dtype)
            x=x*valid; x=F.relu(x+self.c3(x))*valid
        x=self.drop(x);parts=[]
        # Crop before pooling so padded frames are never pooled as real ones.
        for i,ln in enumerate(lengths.tolist()):parts.append(F.adaptive_avg_pool1d(x[i:i+1,:,:ln-4],8))
        return self.head(torch.cat(parts).flatten(1))

def batch(xs,ys):
    lens=torch.tensor([len(x) for x in xs],dtype=torch.long); arr=torch.zeros((len(xs),int(lens.max()),xs[0].shape[1]),dtype=torch.float32)
    for j,x in enumerate(xs):arr[j,:len(x)]=torch.from_numpy(x)
    return arr,lens,torch.tensor(ys,dtype=torch.long)

def score(model, xs,ys):
    model.eval(); log=[]
    with torch.no_grad():
        for start in range(0,len(xs),BATCH):
            x,l,y=batch(xs[start:start+BATCH],ys[start:start+BATCH]);log.append(model(x,l))
    log=torch.cat(log); y=torch.tensor(ys);pred=log.argmax(1);conf=np.zeros((len(labels),len(labels)),int)
    for t,p in zip(ys,pred.tolist()):conf[t,p]+=1
    diag=np.diag(conf);den=conf.sum(0)+conf.sum(1);f1=np.divide(2*diag,den,out=np.zeros(len(labels),float),where=den!=0)
    return {'loss':float(F.cross_entropy(log,y)),'correct':int((pred==y).sum()),'total':len(ys),'macro_f1':float(f1.mean()),'confusion':conf.tolist()}

def run(cfg,seed):
    name,kind,sampling,gap,arch,opt=cfg
    torch.manual_seed(seed);random.seed(seed);rng=np.random.default_rng(seed);torch.set_num_threads(2)
    xtr=[make(r,kind,sampling,gap) for r in D['train']];ytr=[r['target'] for r in D['train']]
    xv=[make(r,kind,sampling,gap) for r in D['val']];yv=[r['target'] for r in D['val']]
    drop=.15 if opt=='tuned' else .3; model=Model(xtr[0].shape[1],arch,drop)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005 if opt=='tuned' else .001,weight_decay=.0001 if opt=='tuned' else .001)
    loss_fn=nn.CrossEntropyLoss(label_smoothing=.05 if opt=='tuned' else 0.)
    best=float('inf');wait=0;state=None
    for epoch in range(1,EPOCHS+1):
        model.train();order=rng.permutation(len(xtr))
        for start in range(0,len(order),BATCH):
            ids=order[start:start+BATCH];x,l,y=batch([xtr[i] for i in ids],[ytr[i] for i in ids])
            optimizer.zero_grad();loss=loss_fn(model(x,l),y);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        val=score(model,xv,yv)
        if val['loss'] < best-1e-5: best=val['loss'];state=(epoch,copy.deepcopy(model.state_dict()),val);wait=0
        else:wait+=1
        if wait>=PATIENCE:break
    best_epoch,weights,val=state
    torch.save({'state_dict':weights,'config':cfg,'seed':seed,'labels':labels,'world_mean':torch.from_numpy(WM),'world_std':torch.from_numpy(WS),
                'body_mean':torch.from_numpy(BM),'body_std':torch.from_numpy(BS),'deployment_ready':False,'warning':'experimental validation-selected'},ROOT/f'models/body-exp-{name}-{seed}.pt')
    return {'config':name,'seed':seed,'parameters':sum(x.numel() for x in model.parameters()),'best_epoch':best_epoch,'epochs_run':epoch,'val':val}

def main():
    results=[]
    for cfg in CONFIGS:
        for seed in SEEDS:
            r=run(cfg,seed);results.append(r);print(cfg[0],seed,'epoch',r['best_epoch'],'val',f"{r['val']['correct']}/{r['val']['total']}",'f1',round(r['val']['macro_f1'],3),flush=True)
    counts={s:{'clips':len(D[s]),'frames':sum(len(r['world']) for r in D[s]),'missing_hands_frames':sum(int((~r['hand_mask'].any(1)).sum()) for r in D[s]),
      'valid_shoulders_frames':sum(int(r['pose_mask'].sum()) for r in D[s]),'clips_no_valid_shoulders':sum(not r['pose_mask'].any() for r in D[s])} for s in D}
    report={'protocol':{'metric':'validation-only exploratory; existing test not read; world_tuned and world_body_cnn_tuned added post hoc for controlled comparisons','seeds':SEEDS,'configs':CONFIGS,'labels':labels,
      'representation':'body xy relative to shoulder midpoint; divided by shoulder distance after aspect-ratio correction; world xyz separately',
      'pose':'both shoulder visibility >= .5, distance >= .05 image heights, otherwise body masked',
      'missing':'zero + masks; interpolation up to 3 internal frames between observed endpoints, offline using future frames',
      'full':'all original frames in temporal CNN, adaptive pooling to 8 bins; zero-pad only to batch maximum and crop prior to pooling',
      'optimizer':'AdamW base 1e-3 decay 1e-3, batch16, dropout .3, cross-entropy, gradient clip 5, max 140, patience 25; tuned uses 5e-4, decay1e-4, dropout .15, label smoothing .05',
      'counts':counts},'runs':results}
    (OUT/'validation-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
