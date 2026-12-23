"""Replay observed dropout masks on clean anchors, using the original pilot criteria."""
import json
from collections import Counter
import numpy as np
from analysis.video_expand import DEST,schedule
from analysis.learn_xyz import DATA,OUT,fuse,interval,CACHE,ROOT
from analysis.loss_compare import events
from analysis.loss_model import norm,align,onset
from analysis.xyz_curves import report


def collect(partial=False, *, extra=None, tag=None, folder=DEST):
    jobs = dict(schedule()) if extra is None else dict(extra)
    rows = json.loads((OUT/'manifest.json').read_bytes())['rows']
    people = {r['video_id']:r['signer'] for r in rows[3000:] if r['split']=='train'}
    assert set(jobs)<=people.keys()
    counts = Counter()
    records = []
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids = z['video_id'].tolist()
            subset = [(i,u) for i,u in enumerate(ids) if u in jobs and (folder/f'{u}-{jobs[u]}.npz').exists()]
            if not subset:
                continue
            off,p,m,w,h,x,y = [z[k] for k in ('offsets','pose','masks','width','height','h0','h1')]
        for i,uid in subset:
            mode = jobs.pop(uid)
            sl = slice(*off[i:i+2])
            pose,mask = p[sl],m[sl].astype(bool)
            aspect = w[i]/h[i]
            old = np.stack((x[sl],y[sl]),1)
            scale = np.array([aspect,1.])
            span = norm((pose[:,11,:2]-pose[:,12,:2])*scale)
            valid = mask[:,2] & (span>.05)
            span = span.clip(.05)
            _,_,anchor = align(old,mask[:,:2],pose,valid,scale,span)
            with np.load(OUT/'clips'/f'{uid}.npz') as z:
                im,world,seen = z['image_xyz'],z['world_xyz'],z['present']
            _,visible,conf = align(im,seen,pose,valid,scale,span)
            def apply(v):
                return fuse(old,mask[:,:2],np.where(v[...,None,None],im,0),
                            np.where(v[...,None,None],world,0),v,pose,mask[:,2],aspect)
            a = apply(seen)
            counts['clips']+=1
            for condition in (mode,'clean'):
                file = folder/f'{uid}-{condition}.npz'
                if not file.exists():
                    continue
                with np.load(file) as z:
                    _,dv,dc = align(z['wrist'][:,:,None,:],z['seen'],pose,valid,scale,span)
                if condition=='clean':
                    counts['controls']+=1
                    counts['changed_controls']+=int(not np.array_equal(visible,dv))
                    continue
                ok = onset(anchor,visible,conf) & conf & onset(anchor,dv,dc)
                for l,s,n in events(ok,dv,dc,anchor,conf):
                    counts['starts']+=1
                    if n==0:
                        counts['censored']+=1
                    b = l+n
                    if not 1<=n<=3 or l<1 or b>=len(conf) or not conf[l-1:b+1,s].all():
                        continue
                    counts['eligible']+=1
                    v = seen.copy()
                    v[np.arange(l,b),a['new_index'][l:b,s]] = False
                    trial = apply(v)
                    if (trial['source'][l:b,s]==2).all():
                        records.append((uid,people[uid],'video',mode,l,s,n,*interval(a,trial,l,s,n,aspect,pose)))
                        counts['accepted']+=1
    if not partial and (jobs or (extra is None and counts['controls']!=220)):
        raise RuntimeError('Incomplete video replay')
    tag = tag or ('partial' if partial else 'expanded')
    d = dict(zip('uid signer kind mode start side length features base target'.split(),map(np.asarray,zip(*records))))
    counts['ids'] = len(set(d['signer']))
    counts['contributing_clips'] = len(set(d['uid']))
    print(counts,flush=True)
    np.savez(DEST/f'{tag}.npz',**d)
    (DEST/f'{tag}.json').write_text(json.dumps(counts,indent=2))
    with np.load(CACHE) as z,np.load(ROOT/'oof.npz') as o:
        mapping = dict(zip(z['signer'],o['folds']))
        assert all(mapping[s]==i for s,i in zip(z['signer'],o['folds']))
        assert set(z['uid']).isdisjoint(d['uid'])
    folds = np.array([mapping.get(s,0) for s in d['signer']])
    report(d,folds,tag)


if __name__=='__main__':
    import sys
    collect('--partial' in sys.argv)
