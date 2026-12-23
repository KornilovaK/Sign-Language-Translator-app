"""Train-only world template recognizer, fixed val gaps shared by all methods."""
import json
import numpy as np
from analysis.learn_xyz import OUT, DATA, fuse, interval
K=OUT/'kinematic'
K.mkdir(exist_ok=True)


def prepare():
    rows={r['video_id']:r for r in json.loads((OUT/'manifest.json').read_bytes())['rows'] if r['split']!='test'}
    rng=np.random.default_rng(77)
    clips=[]
    gaps=[]
    raw=[]
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids=z['video_id'].tolist()
            if not rows.keys() & set(ids):
                continue
            off,p,m,w,h,x,y=[z[k] for k in ('offsets','pose','masks','width','height','h0','h1')]
        for i,u in enumerate(ids):
            if u not in rows:
                continue
            r=rows.pop(u)
            sl=slice(*off[i:i+2])
            pose,mask=p[sl],m[sl].astype(bool)
            aspect=w[i]/h[i]
            old=np.stack((x[sl],y[sl]),1)
            with np.load(OUT/'clips'/f'{u}.npz') as z:
                im,world,seen=z['image_xyz'],z['world_xyz'],z['present']
            a=fuse(old,mask[:,:2],im,world,seen,pose,mask[:,2],aspect)
            idx=np.arange(len(pose))*8//len(pose)
            val=r['split']=='val'
            clips.append((u,r['target'],val,np.stack([a['world_xyz'][idx==j].sum(0)*1000 for j in range(8)]),
                          np.bincount(idx,minlength=8)))
            if val:
                for l,s in zip(*np.nonzero((a['source']==2)&(np.roll(a['source'],1,axis=0)==1))):
                    n=int(np.argmax(a['source'][l:,s]!=2))
                    assert 1<=n<=3
                    raw.append((a["world_xyz"][l-1,s],a["world_xyz"][l+n,s],np.pad(a["image_xyz"][l-1:l+n+1,s],((0,3-n),(0,0),(0,0))),aspect,np.pad(pose[l-1:l+n+1,:17,:2],((0,3-n),(0,0),(0,0))),s,n))
                    gaps.append((len(clips)-1,s,n,np.pad(idx[l:l+n],(0,3-n)),*interval(a,a,l,s,n,aspect,pose)[:2]))
        print(len(clips),len(gaps),flush=True)
    assert not rows
    np.savez(K/"raw.npz",**dict(zip("left right image aspect pose side n".split(),map(np.asarray,zip(*raw)))))
    np.savez(K/'probe.npz',**dict(zip('uid y val sums counts'.split(),map(np.asarray,zip(*clips)))),
             **dict(zip('clip side length bins features base'.split(),map(np.asarray,zip(*gaps)))))


if __name__=='__main__':
    prepare()
