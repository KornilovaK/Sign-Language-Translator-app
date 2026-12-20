"""Screen train-only class DTW matrices for stable bipartitions."""
import json
import numpy as np
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import squareform
from analysis.variation_robustness import DEST,metrics


def partition(m,method='average'):
    return cut_tree(linkage(squareform(m,checks=True),method=method),n_clusters=2).ravel()


def same(a,b):
    return np.array_equal(a,b) or np.array_equal(a,1-b)


def screen(m,ids):
    y=partition(m)
    counts=np.bincount(y)
    multi=[len(set(ids[y==i])) for i in range(2)]
    common=len(set(ids[y==0])&set(ids[y==1]))
    s=[]
    for i,c in enumerate(y):
        a=m[i,y==c].sum()/max(1,counts[c]-1)
        b=m[i,y!=c].mean()
        s.append((b-a)/max(a,b,1e-10) if counts[c]>1 else 0.)
    stable=[]
    for signer in set(ids):
        keep=ids!=signer
        if keep.sum()>=3 and len(set(y[keep]))==2:
            stable.append(same(partition(m[np.ix_(keep,keep)]),y[keep]))
    robustness=sum(stable)/max(1,len(stable))
    linkage_ok=same(y,partition(m,'complete'))
    candidate=bool(min(counts)>=3 and min(multi)>=2 and common>0 and np.mean(s)>=.35
                   and len(stable)>=3 and robustness>=.75 and linkage_ok)
    medoids=[]
    for c in range(2):
        keep=np.where(y==c)[0]
        medoids.append(int(keep[m[np.ix_(keep,keep)].mean(1).argmin()]))
    return dict(groups=y.tolist(),sizes=counts.tolist(),people=multi,shared=common,
                silhouette=float(np.mean(s)),loo=robustness,tests=len(stable),
                complete=linkage_ok,candidate=candidate,medoids=medoids)


def summary(m,ids):
    per=[]
    for i in np.unique(ids):
        a=np.where(ids==i)[0]
        if len(a)<2:continue
        b=[np.median(m[np.ix_(a,np.where(ids==j)[0])]) for j in np.unique(ids) if i!=j]
        if len(b)>=2:
            per.append([np.median(m[np.ix_(a,a)][np.triu_indices(len(a),1)]),np.median(b)])
    if len(per)>=2:return np.median(per,axis=0)


def main():
    records=json.loads((DEST/'pairs.json').read_bytes())
    result=[]
    for k in (1,2):
        cache=[]
        for t,label,r in records:
            if t!=k:continue
            ids=np.array(r['ids'])
            m=np.array(r['matrix'])
            assert np.allclose(m,m.T) and np.allclose(m.diagonal(),0) and np.isfinite(m).all()
            base=summary(m,ids)
            reduced={}
            for i in np.unique(ids):
                keep=ids!=i
                reduced[i]=summary(m[np.ix_(keep,keep)],ids[keep])
            cache.append((base,reduced))
            result.append(dict(hands=k,label=label,clips=r['clips'],**screen(m,ids)))
        rows=[r for r in result if r['hands']==k]
        print(k,len(rows),'shared',sum(r['shared']>0 for r in rows),'candidates',sum(r['candidate'] for r in rows))
        # Compare the same labels before/after deleting each ID globally.
        changes=[]
        for i in sorted(set().union(*(set(d) for _,d in cache))):
            pairs=[(a,d.get(i,a)) for a,d in cache if d.get(i,a) is not None]
            before,after=np.array(pairs).transpose(1,0,2)
            changes.append(dict(signer=i,labels=len(pairs),before=metrics(before).tolist(),after=metrics(after).tolist()))
        print('LOO',len(changes),min(r['labels'] for r in changes),np.min([r['after'] for r in changes],axis=0),np.max([r['after'] for r in changes],axis=0))
        (DEST/f'drop-id-{k}.json').write_text(json.dumps(changes))
    result.sort(key=lambda r:-r['silhouette'])
    for r in result:
        if r['candidate']:print(r['hands'],r['label'],r['sizes'],r['people'],r['shared'],round(r['silhouette'],3),r['loo'])
    (DEST/'clusters.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
