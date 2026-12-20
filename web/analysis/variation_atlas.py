"""Build an offline atlas from original train clips and matching validation predictions."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.stats import spearmanr
from preprocessing.slovo_data import DATA

T=24
ROOT=DATA/'variation-atlas'


def extract(p, visibility=.85, secondary=.10):
    rows=json.loads((p/'train.json').read_bytes())
    ratios=json.loads((p/'train_aspects.json').read_bytes())
    x=np.load(p/'train.npy',mmap_mode='r')
    offsets=np.load(p/'train_offsets.npy')
    with np.load(p/'stats.npz') as z:
        mean,std=z['mean'],z['std']
    groups=defaultdict(list)
    for r,a,b in zip(rows,offsets,offsets[1:]):
        if r['label']=='no_event': continue
        z=x[a:b]
        v=z[:,222:224].astype(bool)
        j=int(v.sum(0).argmax())
        if v.all(1).mean()>=visibility: slots=[0,1]
        elif v[:,j].mean()>=visibility and v[:,1-j].mean()<=secondary: slots=[j]
        else: continue
        orig=z[:,:210]*std[:210]+mean[:210]
        body=orig[:,126:].reshape(-1,2,21,2)
        raw=orig[:,:126].reshape(-1,2,21,3)[...,:2]
        ids=[np.flatnonzero(v[:,k]) for k in slots]
        if any(len(q)<8 or np.diff(q).max()>3 for q in ids): continue
        start=max(q[0] for q in ids)
        end=min(q[-1] for q in ids)
        if end-start<1: continue
        grid=np.linspace(start,end,T)
        def sample(arr):
            return np.stack([np.stack([np.interp(grid,q,col) for col in arr[q,k].reshape(len(q),-1).T],1)
                             for k,q in zip(slots,ids)],1).reshape(T,len(slots),21,2)
        h=sample(body)
        sizes=np.array([np.median(np.linalg.norm(body[q,k,9]-body[q,k,0],axis=1)) for q,k in zip(ids,slots)])
        if sizes.min()<.03: continue
        shape=(h-h[:,:,:1])/sizes[None,:,None,None]
        groups[len(slots),r['label']].append((r['signer'],r['video_id'],h,shape,sample(raw),ratios[r['video_id']],end-start+1))
    for key,clips in sorted(groups.items()):
        counts=Counter(c[0] for c in clips)
        if len(counts)>=3 and sum(i>=2 for i in counts.values())>=2:
            yield key,sorted(clips,key=lambda c:c[:2])


def compare(clips,details):
    n=len(clips)
    users,ids,h,s,raw,aspect,duration=zip(*clips)
    h,s=np.array(h),np.array(s)
    u=np.array([sorted(set(users)).index(k) for k in users])
    a,b=np.triu_indices(n,1)
    wrist=h[:,:,:,0]
    def difference(y):
        d=y[a,:,None]-y[b,None,:]
        return np.linalg.norm(d,axis=-1)
    position=difference(wrist).mean(-1)
    shape=np.sqrt((difference(s[:,:,:,1:])**2).mean(-1)).mean(-1)
    cost=position+shape
    dp=np.full((len(a),T+1,T+1),np.inf)
    pred=np.zeros_like(dp,dtype=np.uint8)
    dp[:,0,0]=0
    for i in range(1,T+1):
        for j in range(max(1,i-4),min(T,i+4)+1):
            c=cost[:,i-1,j-1]
            opts=np.stack([dp[:,i-1,j-1]+c,dp[:,i-1,j],dp[:,i,j-1]])
            dp[:,i,j]=opts.min(0)+c
            pred[:,i,j]=opts.argmin(0)
    def matrix(values):
        m=np.zeros((n,n))
        m[a,b]=m[b,a]=values
        return m
    def stats(m):
        pairs=[]
        for k in np.unique(u):
            idx=np.where(u==k)[0]
            if len(idx)<2: continue
            same=m[np.ix_(idx,idx)][np.triu_indices(len(idx),1)]
            other=[np.median(m[np.ix_(idx,np.where(u==l)[0])]) for l in np.unique(u) if l!=k]
            pairs.append([np.median(same),np.median(other)])
        return np.median(pairs,axis=0).tolist()
    m=matrix(dp[:,-1,-1]/(2*T))
    out=dict(n=n,people=len(set(users)),dtw=stats(m),uniform=stats(matrix(cost.diagonal(axis1=1,axis2=2).mean(1))))
    if not details:return out
    ref=int(m.mean(1).argmin())
    maps=np.tile(np.arange(T),(n,1))
    joint=[]
    components=[]
    for pair,(l,r) in enumerate(zip(a,b)):
        i=j=T
        ii,jj,weights=[],[],[]
        while i and j:
            step=pred[pair,i,j]
            ii.append(i-1);jj.append(j-1);weights.append(2 if step==0 else 1)
            i-=int(step!=2);j-=int(step!=1)
        assert i==j==0 and sum(weights)==2*T
        if ref in (l,r):
            src,dst=(ii,jj) if ref==l else (jj,ii)
            maps[r if ref==l else l]=[round(np.mean([y for x,y in zip(src,dst) if x==t])) for t in range(T)]
        if u[l]!=u[r]:
            joint.append(np.average(np.linalg.norm(s[l,ii]-s[r,jj],axis=-1),axis=0,weights=weights))
        parts=[position[pair,ii,jj],shape[pair,ii,jj]]
        if h.shape[2]==2:
            gap=np.linalg.norm(wrist[:,:,0]-wrist[:,:,1],axis=-1)
            parts.append(abs(gap[l,ii]-gap[r,jj]))
        components.append(np.average(parts,axis=1,weights=weights))
    out.update(parts=[stats(matrix(v)) for v in np.array(components).T],matrix=m.tolist(),ref=ref,
               users=u.tolist(),clips=list(ids),align=maps.tolist(),joints=np.median(joint,axis=0).tolist(),
               aspect=list(aspect),frames=list(map(int,duration)))
    for name,arr in [('body',h),('raw',raw)]:
        out[name]=np.rint(np.array(arr)*1000).astype(int).reshape(n,T,-1).tolist()
    return out


def build(p,details):
    result=[]
    for (hands,label),clips in extract(p):
        result.append(dict(label=label,hands=hands,**compare(clips,details)))
    for k in [1,2]:
        group=[r for r in result if r['hands']==k]
        ds=np.array([r['dtw'] for r in group])
        print(p.parent.name,k,len(group),sum(r['n'] for r in group),np.median(ds,axis=0),
              sum(ds[:,1]>ds[:,0]),flush=True)
        if details:
            print('parts',np.median([r['parts'] for r in group],axis=0),'uniform',np.median([r['uniform'] for r in group],axis=0))
    return result


def errors(p,run,group):
    val=json.loads((p/'val.json').read_bytes())
    pred=run/'analysis/predictions.json'
    if pred.exists():
        predictions=json.loads(pred.read_bytes())
        assert [(r['video_id'],r['target']) for r in val]==[(r['video_id'],r['target']) for r in predictions]
        hits=[r['top'][0]==r['target'] for r in predictions]
    else:
        pred=json.loads((run/'best_val.json').read_bytes())['predictions']
        assert [(r['video_id'],r['target']) for r in val]==[(r['video_id'],r['target']) for r in pred]
        hits=[r['prediction']==r['target'] for r in pred]
    score=defaultdict(list)
    for r,hit in zip(val,hits):score[r['label']].append(hit)
    rows=[[r['label'],r['hands'],r['dtw'][1]-r['dtw'][0],1-np.mean(score[r['label']]),len(score[r['label']])] for r in group]
    rho=[float(spearmanr(*np.array([r[2:4] for r in rows if r[1]==k]).T).statistic) for k in [1,2]]
    print(run.name,rho,flush=True)
    return dict(rows=rows,rho=rho)


def main():
    ROOT.mkdir(exist_ok=True)
    v2=DATA/'balanced-v2/prepared'
    groups=build(v2,True)
    v1=DATA/'prepared'
    models={'CNN · v1':errors(v1,DATA/'runs/cnn01',build(v1,False))}
    for run in sorted((DATA/'runs').glob('*')):
        if not (run/'completed.json').exists() or not (run/'settings.json').exists(): continue
        if json.loads((run/'settings.json').read_bytes()).get('smoke'):continue
        import hashlib
        if json.loads((run/'completed.json').read_bytes())['digest']==hashlib.sha256((v2/'config.json').read_bytes()).hexdigest():
            models[run.name+' · v2']=errors(v2,run,groups)
    obj=dict(groups=groups,models=models)
    payload=json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    (ROOT/'results.json').write_text(payload,encoding='utf8')
    render(payload)


def render(payload):
    extra=ROOT/'robustness'
    if (extra/'screened.json').exists():
        data=json.loads(payload)
        by_key={(r['hands'],r['label']):r for r in json.loads((extra/'screened.json').read_bytes())}
        for r in data['groups']:
            c=by_key.get((r['hands'],r['label']))
            if c and c['clips']==r['clips']:r['cluster']=c
        data['sensitivity']=[json.loads((extra/f'ci-{k}.json').read_bytes()) for k in (1,2)]
        payload=json.dumps(data,ensure_ascii=False,separators=(',',':'))
    template=Path(__file__).with_name('variation_atlas.html').read_text(encoding='utf8')
    (ROOT/'index.html').write_text(template.replace('/*DATA*/null',payload.replace('<',r'\u003c')),encoding='utf8')


if __name__=='__main__':
    main()
