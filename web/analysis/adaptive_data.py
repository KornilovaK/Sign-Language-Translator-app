"""Locate original windows without changing the centre or filling missing context."""
import numpy as np
from analysis.sequence_eval import ROOT, METHODS
from analysis.contact_audit import DATA, masks
from analysis.gap_study import OUT

DEST=ROOT/'adaptive'
DEST.mkdir(exist_ok=True)
SIZES=(11,21,31,41)


def collect():
    z=dict(np.load(ROOT/'windows.npz'))
    centers=np.load(OUT/'samples.npz')['t'][::15]
    keys={u:i for i,u in enumerate(z['uid'])}
    context=np.full((len(keys),41,2,21,2),np.nan,dtype='f')
    pose=np.full((len(keys),41,2,2),np.nan,dtype='f')
    for f in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(f) as a:
            ids,off,p,m,w,h,x,y=[a[k] for k in ('video_id','offsets','pose','masks','width','height','h0','h1')]
        hands=np.stack((x[...,:2],y[...,:2]),1)
        for i,u in enumerate(ids.tolist()):
            if u not in keys: continue
            j=keys[u]
            t=off[i]+centers[j]
            r=min(20,t-off[i],off[i+1]-1-t)
            s=slice(t-r,t+r+1)
            aspect=w[i]/h[i]
            valid,_,count,_=masks(p[s],m[s].astype(bool),aspect)
            scale=np.array([aspect,1.])
            scale/=np.linalg.norm((p[t,11,:2]-p[t,12,:2])*scale)
            a=hands[s]*scale
            b=p[s,15:17,:2]*scale
            cost=lambda c:np.linalg.norm(c[:,:,0]-b,axis=-1).sum(1)
            flip=cost(a)>cost(a[:,::-1])
            a[flip]=a[flip,::-1]
            a[~valid|(count!=2)]=np.nan
            context[j,20-r:21+r]=a
            pose[j,20-r:21+r]=b
    np.testing.assert_allclose(context[:,15:26],z['hands'],atol=2e-6)
    np.testing.assert_allclose(pose[:,15:26],z['wrists'],atol=2e-6)
    for size in SIZES:
        r=size//2
        keep=np.isfinite(context[:,20-r:21+r]).all((1,2,3,4))
        print(size,keep.sum(),len(set(z['signer'][keep])),np.bincount(z['fold'][keep]))
    np.savez(DEST/'context.npz',hands=context,wrists=pose)


if __name__=='__main__':
    collect()
