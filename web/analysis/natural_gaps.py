"""Observe the frozen gate on natural interior dropouts. No pseudo-labels used for fitting."""
from collections import Counter
import json
import numpy as np
from analysis.contact_audit import DATA,masks,stretches
from analysis.contact_expanded import D
from analysis.classic_gate import ClassicalRecovery,OUT

RESULT=OUT/'natural'
RESULT.mkdir(exist_ok=True)


def prepare(h,p,m,aspect):
    valid,_,count,_=masks(p,m,aspect)
    scale=np.array([aspect,1.])
    hands=h[...,:2]*scale
    wrists=p[:,15:17,:2]*scale
    cost=np.linalg.norm(hands[:,:,None,0]-wrists[:,None],axis=-1)
    cost=np.where(m[:,:2,None],cost,0)
    flip=cost[:,0,0]+cost[:,1,1]>cost[:,0,1]+cost[:,1,0]
    seen=m[:,:2].copy()
    hands[flip]=hands[flip,::-1]
    seen[flip]=seen[flip,::-1]
    return valid,count,hands,wrists,seen,np.linalg.norm((p[:,11,:2]-p[:,12,:2])*scale,axis=1)


def inspect(data,l,b,gate):
    valid,count,h,w,seen,span=data
    n=b-l
    if l==0 or b==len(h):return 'edge',None
    if n>9:return 'long',None
    if n%2==0:return 'even',None
    if not (seen[l:b]==seen[l]).all():return 'changing_mask',None
    mode=2 if not seen[l].any() else int(np.argmin(seen[l]))
    mid=(l+b)//2
    for radius in (10,5):
        if mid<radius or mid+radius>=len(h):continue
        sl=slice(mid-radius,mid+radius+1)
        if not valid[sl].all():continue
        a=gate.apply(h[sl].transpose(1,0,2,3)/span[mid],w[sl].transpose(1,0,2)/span[mid],
                     seen[sl].T,n,mode,1.)
        if a['risk'] is None:continue
        target=a['points'][:,radius]*span[mid]
        return 'scored',dict(mode=mode,window=a['window'],risk=a['risk'],method=a['method'],
                             middle=target.tolist(),width=float(span[mid]))
    return 'context',None


def run():
    gate=ClassicalRecovery()
    study=json.loads((D/'selection.json').read_bytes())
    train={x['video_id']:x['signer'] for x in json.loads((DATA/'balanced-v2/prepared/train.json').read_bytes()) if x['label']!='no_event'}
    all_gaps=[];pilot=[];controls=Counter()
    for f in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(f) as z:
            ids,off,p,m,w,h,x,y=[z[k] for k in ('video_id','offsets','pose','masks','width','height','h0','h1')]
        hands=np.stack((x,y),1)
        for i,u in enumerate(ids.tolist()):
            if u not in train:continue
            s=slice(*off[i:i+2])
            data=prepare(hands[s],p[s],m[s].astype(bool),w[i]/h[i])
            count=data[1]
            if u in study and study[u][0]!='loss':
                controls[study[u][0]]+=1
            if not (count==2).any():
                if u in study and study[u][0]=='loss':pilot.append(dict(uid=u,status='never_two'))
                continue
            for l,b in stretches(count<2):
                l,b=int(l),int(b)
                status,info=inspect(data,l,b,gate)
                row=dict(uid=u,signer=train[u],start=l,length=b-l,status=status,**(info or {}))
                if u in study and study[u][0]=='loss' and l<=study[u][1]<b:pilot.append(row)
                if l and b<len(count):all_gaps.append(row)
    assert len(pilot)==300
    for label,rows in [('pilot',pilot),('bounded',all_gaps)]:
        print(label,len(rows),len({x['uid'] for x in rows}),Counter(x['status'] for x in rows),
              [(t,sum(x.get('risk',2)<=t for x in rows)) for t in (.05,.1,.2,1.)],flush=True)
        (RESULT/(label+'.json')).write_text(json.dumps(rows,allow_nan=False))
    print(controls)


if __name__=='__main__':
    run()
