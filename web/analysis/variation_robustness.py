"""Train v2 only. Paired label bootstrap, threshold sensitivity and two-cluster screening."""
import json
import numpy as np
from analysis.variation_atlas import DATA,ROOT,extract,compare

SEED=20261220
BASE=(85,10)
GRID=[BASE,(70,10),(80,10),(90,10),(95,10),(85,5),(85,20)]
P=DATA/'balanced-v2/prepared'
DEST=ROOT/'robustness'


def collect():
    DEST.mkdir(exist_ok=True,parents=True)
    base={}
    for threshold,secondary in GRID:
        entries=[]
        for (k,label),clips in extract(P,threshold/100,secondary/100):
            if secondary!=10 and k==2:continue
            if (threshold,secondary)==BASE:
                result=compare(clips,True)
                base[k,label]=dict(matrix=result['matrix'],ids=[c[0] for c in clips],clips=result['clips'])
            else:
                result=compare(clips,False)
            entries.append([k,label,len(clips),*result['dtw']])
        (DEST/f'grid-{threshold}-{secondary}.json').write_text(json.dumps(entries,ensure_ascii=False))
        print(threshold,secondary,len(entries),flush=True)
        if (threshold,secondary)==BASE:
            (DEST/'pairs.json').write_text(json.dumps([[k,l,v] for (k,l),v in base.items()],ensure_ascii=False))


def metrics(x):
    w,a=np.median(x,axis=-2).T
    return np.stack([w,a,a/w,np.median(x[...,1]-x[...,0],axis=-1),(x[...,1]>x[...,0]).mean(axis=-1)],axis=-1)


def uncertainty():
    rng=np.random.default_rng(SEED)
    for k in (1,2):
        rows=[]
        for primary,secondary in GRID:
            if k==2 and secondary!=10:continue
            d={label:(n,w,a) for t,label,n,w,a in json.loads((DEST/f'grid-{primary}-{secondary}.json').read_bytes()) if t==k}
            if (primary,secondary)==BASE:base=d
            x=np.array(list(d.values()))
            z=x[:,1:]
            boot=np.concatenate([metrics(z[rng.integers(len(z),size=(250,len(z)))]) for _ in range(40)])
            shared=sorted(base.keys()&d.keys())
            def common(data):return metrics(np.array([data[l][1:] for l in shared]))
            rows.append(dict(primary=primary,secondary=secondary,classes=len(d),clips=int(x[:,0].sum()),
                             estimate=metrics(z).tolist(),ci=np.percentile(boot,[2.5,97.5],axis=0).tolist(),
                             shared=len(shared),paired=common(d).tolist(),reference=common(base).tolist()))
        print(k,rows[0])
        for r in rows:print(k,r['primary'],r['secondary'],r['classes'],r['clips'],np.round(r['estimate'][2:],3),r['shared'],round(r['paired'][2],3),round(r['reference'][2],3))
        (DEST/f'ci-{k}.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    collect()
    uncertainty()
