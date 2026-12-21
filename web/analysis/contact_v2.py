"""Conservative second-stage gate. No target hand coordinates enter validation."""
from collections import Counter
import hashlib
import json
import numpy as np
from analysis.contact_score import D,norm,distance

PARENTS=[0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19]


def bones(hand):
    return norm(hand[1:]-hand[PARENTS])


def check(x,history,seen,t,wrist):
    reasons=[]
    info=[]
    for i,hand in enumerate(x):
        b=bones(hand)
        palm=norm(hand[9]-hand[0])
        # Projected 2D lengths can shorten under foreshortening.
        if b.max()>.43 or b.sum()<.38 or b.sum()>3.6 or palm<.08:
            reasons.append('geometry')
        if norm(hand[0]-wrist[i])>.225:
            reasons.append('wrist')
        refs=[]
        for direction in (-1,1):
            for dt in range(1,9):
                k=t+direction*dt
                if not 0<=k<len(history):break
                choices=history[k,seen[k,:2]]
                if not len(choices):continue
                # Assign each observed wrist to only one candidate.
                costs=norm(choices[:,None,0]-x[None,:,0])
                if len(choices)==2:
                    j=i if costs.trace()<=costs[:,::-1].trace() else 1-i
                elif costs[0].argmin()==i:j=0
                else:continue
                if costs[j,i]>.16+.105*dt:continue
                refs.append((direction*dt,choices[j]))
                break
        if not refs:
            reasons.append('no_context')
            info.append(None)
            continue
        ratio=b.sum()/max(.001,np.median([bones(y).sum() for _,y in refs]))
        if not .55<=ratio<=1.85:reasons.append('bone_scale')
        if len(refs)==2:
            (l,a),(r,c)=refs
            expected=(a*r-c*l)/(r-l)
            delta=norm(expected-hand).mean()
            if delta>.115+.055*min(r,-l):reasons.append('trajectory')
        else:
            dt,y=refs[0]
            delta=norm(y-hand).mean()
            if delta>.115+.095*abs(dt):reasons.append('motion')
        info.append(dict(offsets=[k for k,_ in refs],ratio=float(ratio),delta=float(delta)))
    return sorted(set(reasons)),info


def run():
    rows=json.loads((D/'scores.json').read_bytes())
    tasks=[]; report=[]
    for r in rows:
        if 'ensemble' not in r['methods']:continue
        u=r['uid'];t=r['frame']
        with np.load(D/(u+'.input.npz')) as raw,np.load(D/(u+'.out.npz')) as det,np.load(D/(u+'.pairs.npz')) as pairs:
            p=raw['p'][t,:,:2];size=det['size']
            scale=size/norm((p[11]-p[12])*size)
            x=pairs['ensemble']
            m=raw['m'].astype(bool);m[t]=False
            h=raw['old'][...,:2]*scale;h[t]=np.nan
            why,info=check(x*scale,h,m,t,p[15:17]*scale)
            key=hashlib.sha256(u.encode()+str(t).encode()+x.tobytes()).hexdigest()[:20]
            report.append(dict(id=key,uid=u,frame=t,group=r['group'],v2=not why,reasons=why,
                               context=info,error=r['methods']['ensemble']['error']))
            tasks.append(dict(id=key,uid=u,frame=t,n=len(m),points=x.tolist()))
    # Record all decisions before joining the previous subjective assessments.
    (D/'decisions.json').write_text(json.dumps(report,indent=2))
    (D/'blind.json').write_text(json.dumps(tasks))
    visual={x['uid']:x['rating'] for x in json.loads((D/'review/visual.json').read_bytes()) if x['method']=='ensemble'}
    for group in ('loss','masked','single'):
        for v in [1,2]:
            sub=[r for r in report if r['group']==group and (v==1 or r['v2'])]
            print(group,v,len(sub),Counter(visual.get(r['uid']) for r in sub),
                  [sum(r['error']<tau for r in sub) for tau in (.05,.10)] if group=='masked' else '')
    print(Counter(reason for r in report if r['group']=='loss' for reason in r['reasons']))


if __name__=='__main__':
    run()
