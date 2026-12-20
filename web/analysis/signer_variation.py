"""Exploratory train-only comparison. Run with SLOVO_SPLIT=v2 from web."""
from collections import defaultdict
import json
import numpy as np
from preprocessing.slovo_data import OUT

T = 24


def representation(x, mean, std):
    # Restrict pilot to predominantly single-track clips, no mirroring.
    valid = x[:, 222:224].astype(bool)
    slot = int(valid.sum(0).argmax())
    if valid[:, slot].mean() < .85 or valid[:, 1-slot].mean() > .1:
        return
    ids = np.flatnonzero(valid[:, slot])
    if len(ids) < 8 or np.diff(ids).max() > 3:
        return
    points = (x[ids, 126:210]*std[126:210]+mean[126:210]).reshape(-1,2,21,2)[:,slot]
    shape = points - points[:, :1]
    scale = np.median(np.linalg.norm(shape[:,9], axis=-1))
    if scale < .03:
        return
    seq = np.concatenate([points[:,0], (shape[:,1:]/scale).reshape(len(ids),40)],axis=1)
    grid = np.linspace(ids[0],ids[-1],T)
    return np.stack([np.interp(grid,ids,column) for column in seq.T],axis=1)


def distances(a,b):
    def rms(start,end):
        p,q=a[:,:,start:end],b[:,:,start:end]
        # Batch matmul keeps pairs independent.
        d=(p*p).sum(2)[:,:,None]+(q*q).sum(2)[:,None,:]-2*(p@q.transpose(0,2,1))
        return np.sqrt(d.clip(min=0)/((end-start)//2))
    wrist,shape=rms(0,2),rms(2,42)
    cost=wrist+shape
    dp=np.full((len(a),T+1,T+1),np.inf)
    dp[:,0,0]=0
    # Symmetric DTW. Diagonal steps count twice, total weight always 2T.
    for i in range(1,T+1):
        for j in range(max(1,i-4),min(T,i+4)+1):
            c=cost[:,i-1,j-1]
            dp[:,i,j]=np.minimum(dp[:,i-1,j-1]+c,np.minimum(dp[:,i-1,j],dp[:,i,j-1]))+c
    return np.stack([cost.diagonal(axis1=1,axis2=2).mean(1),dp[:,T,T]/(2*T),
                     wrist.diagonal(axis1=1,axis2=2).mean(1),shape.diagonal(axis1=1,axis2=2).mean(1)],1)


def main():
    rows=json.loads((OUT/'train.json').read_bytes())
    x=np.load(OUT/'train.npy',mmap_mode='r')
    off=np.load(OUT/'train_offsets.npy')
    with np.load(OUT/'stats.npz') as z:
        mean,std=z['mean'],z['std']
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        if row['label']=='no_event': continue
        seq=representation(x[off[i]:off[i+1]],mean,std)
        if seq is not None: groups[row['label']].append((row['signer'],seq))
    pairs=[(label,s,t,a,b) for label,items in groups.items()
           for i,(s,a) in enumerate(items) for t,b in items[:i]]
    ds=defaultdict(lambda:defaultdict(list))
    for i in range(0,len(pairs),256):
        batch=pairs[i:i+256]
        scores=distances(*[np.stack([p[k] for p in batch]) for k in (3,4)])
        for (label,s,t,_,_),score in zip(batch,scores):
            ds[label][s,t].append(score)
            if s!=t: ds[label][t,s].append(score)
    out={}
    for label,group in ds.items():
        matched=[]
        for s,t in group:
            if s!=t: continue
            other=[np.median(v,axis=0) for (a,b),v in group.items() if a==s and a!=b]
            if len(other)>=2:
                matched.append([np.median(group[s,s],axis=0),np.median(other,axis=0)])
        if len(matched)<2: continue
        within,across=np.median(matched,axis=0)
        out[label]=dict(clips=len(groups[label]),signers=len(set(s for s,_ in groups[label])),
                        repeated=len(matched),within=within.tolist(),across=across.tolist())
    data=np.array([[r['within'],r['across']] for r in out.values()])
    print(len(out),sum(r['clips'] for r in out.values()),np.median(data,axis=0),(data[:,1]>data[:,0]).sum(0))
    print({k:out[k] for k in ['Привет!','я','Я','плакать','короткий'] if k in out})
    result=dict(columns=['combined_uniform','combined_dtw','wrist_uniform','shape_uniform'],labels=out)
    (OUT.parent/'signer_variation_train.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
