"""Target is never used to estimate interpolation or consensus. Compare in shoulder units."""
import json
from itertools import permutations
from collections import Counter
import cv2
import numpy as np
from analysis.contact_expanded import D

norm=lambda a:np.linalg.norm(a,axis=-1)


def align(points,wrist):
    points=points[np.isfinite(points).all((1,2))]
    if len(points)<2:return None
    return min((points[[i,j]] for i,j in permutations(range(len(points)),2)),
               key=lambda x:norm(x[:,0]-wrist).sum())


def distance(a,b):
    return min(norm(a-x).mean(1).max() for x in [b,b[::-1]])


def interp(old,m,t):
    both=np.flatnonzero(m[:,:2].all(1))
    left=both[both<t];right=both[both>t]
    if not len(left) or not len(right):return None
    i,j=left[-1],right[0]
    if j-i>6:return None
    a,b=old[i],old[j]
    if norm(a-b).mean()>norm(a-b[::-1]).mean():b=b[::-1]
    return (a*(j-t)+b*(t-i))/(j-i)


def valid(x,wrist):
    # Distinct skeletons with plausible wrist and palm scale.
    if x is None:return False
    palm=norm(x[:,0]-x[:,9])
    return (norm(x[0]-x[1]).mean()>.085 and norm(x[:,0]-wrist).max()<.35
            and palm.min()>.055 and palm.max()<.65)


def consensus(preds,wrist):
    candidates={k:p for k,p in preds.items() if valid(p,wrist)}
    def family(k):
        return 'roi' if k in ('base','tight','wide','low','high') else ('video' if k in ('forward','reverse') else k)
    ranked=[]
    for k,x in candidates.items():
        votes={family(j) for j,y in candidates.items() if distance(x,y)<.095}
        if len(votes)>=2:
            ranked.append((len(votes),-norm(x[:,0]-wrist).mean(),k))
    return candidates[max(ranked)[2]] if ranked else None


def evaluate(u,item):
    group,t,label,signer=item
    with np.load(D/(u+'.input.npz')) as inp,np.load(D/(u+'.out.npz')) as det:
        p=inp['p'][t,:,:2];m=inp['m'].astype(bool)
        size=det['size'];scale=size/norm((p[11]-p[12])*size)
        old=inp['old'][...,:2]*scale
        wrist=p[15:17]*scale
        preds={k:align(det[k]*scale,wrist) for k in det.files if k!='size'}
        est=interp(old,m,t)
        preds['interp']=align(est,wrist) if est is not None else None
        preds['ensemble']=consensus(preds,wrist)
        row=dict(uid=u,group=group,frame=t,label=label,signer=signer,original=int(m[t,:2].sum()),methods={})
        for k,x in preds.items():
            if x is None:continue
            row['methods'][k]=dict(plausible=bool(valid(x,wrist)),duplicate=bool(norm(x[0]-x[1]).mean()<=.085),
                                    error=float(distance(x,old[t])) if group=='masked' else None)
        np.savez(D/(u+'.pairs.npz'),**{k:x/scale for k,x in preds.items() if x is not None})
        return row


def run():
    items=json.loads((D/'selection.json').read_bytes())
    rows=[evaluate(u,item) for u,item in items.items()]
    (D/'scores.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    for g in ['loss','masked','single']:
        group=[r for r in rows if r['group']==g]
        print(g,len(group),len(set(r['label'] for r in group)),Counter(r['signer'][:8] for r in group).most_common(3))
        for k in ['full','base','tight','wide','low','high','forward','reverse','split','interp','lite','ensemble']:
            n=[r['methods'][k] for r in group if k in r['methods']]
            print(k,len(n),sum(x['plausible'] for x in n),sum(x['duplicate'] for x in n),
                [sum(x['error']<t for x in n) for t in [.05,.1,.15]] if g=='masked' else '')
    print('unique',sum(bool(r['methods']) for r in rows[:300]))


if __name__=='__main__':
    run()
