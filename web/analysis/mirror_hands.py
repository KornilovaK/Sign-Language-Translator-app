"""Read-only hand audit and deterministic fault injection on train v2."""
from analysis.mirror_scan import ROOT, DATA
from signscope.tracking import track as tracker
from analysis.audit_train_quality import inspect
import json
import numpy as np

def stats(h,p,m,a):
    scale=np.array([a,1.])
    norm=lambda v:np.linalg.norm(v,axis=-1)
    unit=norm((p[:,11,:2]-p[:,12,:2])*scale).clip(.05)
    w=p[:,15:17,:2]*scale
    arm=norm(w-p[:,13:15,:2]*scale)/unit[:,None]
    d=norm(h[:,:,None,0,:2]*scale-w[:,None])/unit[:,None,None]
    votes=(m[:,:2]&m[:,2,None]&(unit[:,None]>.05)&(d.min(2)<.22)&(abs(d[:,:,0]-d[:,:,1])>.15))
    nearest=d.argmin(2)
    votes &= np.take_along_axis((arm>.07)&(arm<1.5),nearest,1)
    count=[int((votes&(nearest==j)).sum()) for j in range(2)]
    side=int(np.argmax(count)) if max(count)>=max(8,.60*len(m)) and min(count)<=.1*len(m) else -1
    return side,count,votes,nearest

def run(legacy=False):
    from functools import partial
    track=partial(tracker,conservative=not legacy)
    output='all-hands.jsonl' if legacy else 'all-hands-v2.jsonl'
    train={r['video_id'] for r in json.loads((DATA/'balanced-v2/train.json').read_bytes()) if r['training_label']!='no_event'}
    rng=np.random.default_rng(704)
    with (ROOT/output).open('w') as out:
        for file in sorted((DATA/'features').glob('*/*.npz')):
            with np.load(file) as z:
                x={k:z[k] for k in z.files}
            for i,u in enumerate(x['video_id'].tolist()):
                l,r=x['offsets'][i:i+2]
                h=np.stack([x['h0'][l:r],x['h1'][l:r]],1)
                m=x['masks'][l:r].astype(bool)
                p=x['pose'][l:r];a=float(x['width'][i]/x['height'][i])
                side,count,votes,near=stats(h,p,m,a)
                rec=dict(train=u in train,uid=u,side=side,votes=count,n=len(m))
                flips=track(h,p,m,a)
                before=inspect(h,p,m,a)
                hh=h.copy();mm=m.copy()
                hh[flips]=h[flips,::-1];mm[flips,:2]=m[flips,:2][:,::-1]
                after=inspect(hh,p,mm,a)
                rec.update(before=before['swap_frames'],after=after['swap_frames'],changed=np.flatnonzero(flips).tolist(),dual=before['dual_swaps'])
                # Eligible windows defined without using track() or its predictions.
                ok=(votes==(m[:,:2])).all(1)&(~votes|(near==[0,1])).all(1)
                state=m[:,0].astype(int)+2*m[:,1]
                runs=np.split(np.arange(len(m)),np.flatnonzero(np.diff(state*ok))+1)
                eligible=[s for s in runs if len(s)>=12 and ok[s[0]] and state[s[0]]]
                if eligible and u in train:
                    t=max(eligible,key=len);n=len(t)
                    length=int(rng.choice([1,3,6]));b=int(rng.integers(2,n-length-1))
                    y=np.zeros(n,bool);y[b:b+length]=True
                    ht=h[t].copy();mt=m[t].copy()
                    clean=track(ht,p[t],mt,a)
                    ht[y]=ht[y,::-1];mt[y,:2]=mt[y,:2][:,::-1]
                    pred=track(ht,p[t],mt,a)
                    rec['bench']=[int(state[t[0]]==3),n,length,int(clean.sum()),int((pred&y).sum()),int((pred&~y).sum()),int(np.array_equal(pred,y))]
                print(json.dumps(rec),file=out)
            out.flush();print(file.name,flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--legacy',action='store_true')
    run(parser.parse_args().legacy)
