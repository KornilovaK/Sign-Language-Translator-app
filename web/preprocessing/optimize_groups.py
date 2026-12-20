"""Seeded local search using only counts per signer and label."""
import numpy as np

def optimize(rows,people,labels):
    rng=np.random.default_rng(20261220)
    p={s:i for i,s in enumerate(people)}
    l={s:i for i,s in enumerate(labels)}
    mat=np.zeros((len(p),len(l)),dtype=np.int32)
    for r in rows: mat[p[r['signer_id']],l[r['label']]]+=1
    target=mat.sum(0)*.2
    def cost(c):
        return (4000*(c==0).sum()+500*np.maximum(6-c[0],0).sum()
                +np.sum(np.abs(c[1:]-target)*4/target)
                +.02*np.abs(c[1:].sum(1)-len(rows)*.2).sum())
    n=round(len(p)*.15)
    a=rng.permutation([0]*(len(p)-2*n)+[1]*n+[2]*n)
    c=np.stack([mat[a==i].sum(0) for i in range(3)])
    value=cost(c)
    best,chosen=value,a.copy()
    for k,(i,j) in enumerate(rng.integers(len(p),size=(200000,2))):
        u,v=a[i],a[j]
        if u==v: continue
        d=mat[j]-mat[i]
        c[u]+=d
        c[v]-=d
        score=cost(c)
        if score<=value or rng.random()<np.exp((value-score)/max(1,80*(1-k/200000))):
            a[i],a[j]=v,u
            value=score
            if value<best: best,chosen=value,a.copy()
        else:
            c[u]-=d
            c[v]+=d
    return {s:('train','val','test')[chosen[i]] for i,s in enumerate(people)}
