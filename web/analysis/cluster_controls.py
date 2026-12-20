"""Check simple acquisition and tracking confounds for shortlisted train groups."""
import json
import numpy as np
from analysis.variation_robustness import DEST,P
from analysis.variation_clusters import same


def main():
    clusters=json.loads((DEST/'clusters.json').read_bytes())
    rows=json.loads((P/'train.json').read_bytes())
    lookup={r['video_id']:i for i,r in enumerate(rows)}
    ratios=json.loads((P/'train_aspects.json').read_bytes())
    x=np.load(P/'train.npy',mmap_mode='r')
    off=np.load(P/'train_offsets.npy')
    with np.load(P/'stats.npz') as z:
        mean,std=z['mean'][126:210],z['std'][126:210]
    for r in clusters:
        if not r['candidate']:continue
        flags={}
        for uid in r['clips']:
            i=lookup[uid]
            z=x[off[i]:off[i+1]]
            v=z[:,222:224].astype(bool)
            h=(z[:,126:210]*std+mean).reshape(-1,2,21,2)
            def add(name,value):flags.setdefault(name,[]).append(int(value))
            add('широкий кадр',ratios[uid]>1)
            if r['hands']==1:
                j=int(v.sum(0).argmax())
                add('слот',j)
                points=h[v[:,j],j]
                add('сторона запястья',np.median(points[:,0,0])>0)
                u=points[:,5]-points[:,0]
                w=points[:,17]-points[:,0]
                add('ориентация ладони',np.median(u[:,0]*w[:,1]-u[:,1]*w[:,0])>0)
            else:
                both=h[v.all(1)]
                motion=np.linalg.norm(np.diff(both[:,:,0],axis=0),axis=-1).sum(0)
                add('более подвижный слот',motion[0]>motion[1])
                add('более высокий слот',np.median(both[:,0,0,1]-both[:,1,0,1])>0)
                add('порядок запястий',np.median(both[:,0,0,0]-both[:,1,0,0])>0)
        r['flags']=[name for name,values in flags.items() if same(np.array(values),np.array(r['groups']))]
        print(r['hands'],r['label'],r['flags'])
    (DEST/'screened.json').write_text(json.dumps([r for r in clusters if r['candidate']],ensure_ascii=False,indent=2))




def matched_slots():
    from analysis.variation_clusters import summary
    from analysis.variation_robustness import metrics
    pairs=json.loads((DEST/'pairs.json').read_bytes())
    rows=json.loads((P/'train.json').read_bytes())
    x=np.load(P/'train.npy',mmap_mode='r')
    off=np.load(P/'train_offsets.npy')
    idx={r['video_id']:i for i,r in enumerate(rows)}
    def slot(uid):
        i=idx[uid]
        return x[off[i]:off[i+1],222:224].sum(0).argmax()
    matched=[]
    for k,label,r in pairs:
        if k!=1:continue
        ids=np.array(r['ids'])
        m=np.array(r['matrix'])
        slots=np.array([slot(uid) for uid in r['clips']])
        by_slot=[]
        for j in (0,1):
            keep=slots==j
            part=summary(m[np.ix_(keep,keep)],ids[keep])
            if part is not None:by_slot.append(part)
        if by_slot:
            matched.append((summary(m,ids),np.median(by_slot,axis=0)))
    a,b=np.array(matched).transpose(1,0,2)
    print('matched labels',len(matched),metrics(a),metrics(b))
    (DEST/'matched.json').write_text(json.dumps(dict(n=len(matched),before=metrics(a).tolist(),after=metrics(b).tolist())))


if __name__=='__main__':
    main()
    matched_slots()
    from analysis.variation_atlas import ROOT,render
    render((ROOT/'results.json').read_text(encoding='utf8'))
