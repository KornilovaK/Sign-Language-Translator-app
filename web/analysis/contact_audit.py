"""Screen for proximity using Pose only. Never infer physical contact from projection."""
import json
from collections import Counter
import numpy as np
from preprocessing.slovo_data import DATA
OUT=DATA/'contact-study'
TH=(.2,.3,.4)


def masks(pose,m,aspect):
    pts=pose[:,:,:2]*[aspect,1.]
    norm=lambda a: np.linalg.norm(a,axis=-1)
    width=norm(pts[:,11]-pts[:,12])
    arm=norm(pts[:,13:15]-pts[:,15:17])/width.clip(.05)[:,None]
    inside=((pose[:,15:17,:2]>.015)&(pose[:,15:17,:2]<.985)).all((1,2))
    valid=m[:,2] & (width>.05) & inside & ((arm>.07)&(arm<1.6)).all(1)
    dist=norm(pts[:,15]-pts[:,16])/width.clip(.05)
    counts=m[:,:2].sum(1)
    prev=np.r_[False,counts[:-1]==2]
    return valid,dist,counts,prev


def stretches(a):
    return np.flatnonzero(np.diff(np.r_[False,a,False])).reshape(-1,2)


def run():
    OUT.mkdir(exist_ok=True)
    meta={r['video_id']:(s,r['source_gloss']) for s in ('train','val','test')
          for r in json.loads((DATA/'balanced-v2'/f'{s}.json').read_bytes())}
    rows=[]
    for f in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(f) as z:
            a={k:z[k] for k in ('video_id','width','height','pose','masks','offsets')}
        for i,u in enumerate(a['video_id'].tolist()):
            s,label=meta[u]
            lo,hi=a['offsets'][i:i+2]
            m=a['masks'][lo:hi].astype(bool)
            p=a['pose'][lo:hi]
            valid,d,c,prev=masks(p,m,a['width'][i]/a['height'][i])
            r=dict(uid=u,label=label,split=s,n=len(m),valid=int(valid.sum()))
            for name,b in [('near'+str(int(t*100)),valid&(d<t)) for t in TH]+[('far',valid&(d>=.6))]:
                r[name]=[int(x.sum()) for x in (b,b&(c<2),b&(c==0),b&prev,b&prev&(c<2))]
            near=valid&(d<.3)
            gaps=[(int(l),int(h)) for l,h in stretches(near&(c<2)) if h-l>=3]
            r['gaps']=gaps
            r['bounded']=[(l,h) for l,h in gaps if 2 in c[max(0,l-5):l] and 2 in c[h:h+5]]
            r['pilot']={}
            for key,cond in [('loss',near&(c<2)),('retained',near&(c==2)),('far',valid&(d>=.6)&(c==2))]:
                intervals=[(l,h) for l,h in stretches(cond) if h-l>=3]
                if intervals:
                    l,h=max(intervals,key=lambda t:t[1]-t[0])
                    r['pilot'][key]=int((l+h-1)//2)
            rows.append(r)
    assert len(rows)==len(meta)==len({r['uid'] for r in rows})==20400
    (OUT/'audit.json').write_text(json.dumps(rows,ensure_ascii=False))
    print(Counter(r['split'] for r in rows))
    for group in ('gesture','no_event'):
        sub=[r for r in rows if (r['label']=='no_event')==(group=='no_event')]
        print(group,len(sub),sum(r['n'] for r in sub),sum(r['valid'] for r in sub))
        for k in ('near20','near30','near40','far'):
            n,b,z,prev,l=np.sum([r[k] for r in sub],axis=0)
            print(k,n,b,z,prev,l,round(b/n,4),round(l/prev,4),sum(bool(r[k][0]) for r in sub))
        print('gaps, bounded',*[sum(bool(r[k]) for r in sub) for k in ('gaps','bounded')])
    rng=np.random.default_rng(512)
    selected={}
    for key,n in [('loss',36),('retained',12),('far',12)]:
        pool=[r for r in rows if r['split']=='train' and r['label']!='no_event' and key in r['pilot'] and r['uid'] not in selected]
        for i in rng.choice(len(pool),n,replace=False):
            r=pool[i];selected[r['uid']]=[key,r['pilot'][key]]
    for r in rows:
        if r['uid'].startswith(('b45703d1','e318de57','3ab1fea3','b047f8c8')):
            selected.setdefault(r['uid'],['case',r['n']//2])
    (OUT/'selection.json').write_text(json.dumps(selected))


if __name__=='__main__':
    run()
