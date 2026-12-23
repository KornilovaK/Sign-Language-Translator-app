"""Controlled world-coordinate dropout, retaining only independent old image detections."""
import json
import numpy as np
from analysis.learn_xyz import OUT,DATA,interval,fuse
from preprocessing.detection_fusion import align,norm

D=OUT/'k15'
D.mkdir(exist_ok=True)
BINS=[(1,3),(4,6),(7,10),(11,15)]


def prepare():
    rows={r['video_id']:r for r in json.loads((OUT/'manifest.json').read_bytes())['rows']
          if r['split'] in ('train','val')}
    rng=np.random.default_rng(1505)
    records=[]
    for file in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(file) as z:
            ids=z['video_id'].tolist()
            if not set(ids)&rows.keys():
                continue
            off,p,m,w,h,x,y=[z[k] for k in ('offsets','pose','masks','width','height','h0','h1')]
        for i,u in enumerate(ids):
            if u not in rows:
                continue
            row=rows.pop(u)
            sl=slice(*off[i:i+2])
            pose,mask=p[sl],m[sl].astype(bool)
            aspect=w[i]/h[i]
            old=np.stack((x[sl],y[sl]),1)
            with np.load(OUT/'clips'/f'{u}.npz') as z:
                im,world,seen=z['image_xyz'],z['world_xyz'],z['present']
            a=fuse(old,mask[:,:2],im,world,seen,pose,mask[:,2],aspect)
            scale=np.array([aspect,1])
            span=norm((pose[:,11,:2]-pose[:,12,:2])*scale)
            order,_,ok=align(old,mask[:,:2],pose,mask[:,2]&(span>.05),scale,span.clip(.05))
            valid=ok & a['pose_supported'] & a['world_present']
            cum=np.pad(np.cumsum(~valid,axis=0),((1,0),(0,0)))
            for lo,hi in BINS:
                n=int(rng.integers(lo,hi+1))
                if n+2>len(valid):
                    continue
                choices=np.argwhere(cum[n+2:]==cum[:-n-2])
                if not len(choices):
                    continue
                start,s=choices[rng.integers(len(choices))]
                l=start+1
                trial=dict(image_xyz=a['image_xyz'].copy(),world_xyz=a['world_xyz'].copy())
                trial['image_xyz'][l:l+n,s]=old[np.arange(l,l+n),order[l:l+n,s]]
                trial['world_xyz'][l:l+n,s]=0
                records.append((u,row['signer'],row['split']=='val',l,s,n,len(valid),
                                *interval(a,trial,l,s,n,aspect,pose,max_gap=15)))
        print(len(rows),len(records),flush=True)
    assert not rows
    np.savez(D/'data.npz',**dict(zip('uid signer val start side length frames features base target'.split(),
                                    map(np.asarray,zip(*records)))))


if __name__=='__main__':
    prepare()
