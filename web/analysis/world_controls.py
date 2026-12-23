"""Cache image-guided and depth-guided controls from the train pilot."""
import json
import numpy as np
from preprocessing.extract_pairs import DATA, OUT
from preprocessing.detection_fusion import fuse, norm
from preprocessing.world_fill import estimate, gaps

DEST = OUT/'world-risk-v1'
FEATURES = ['length','motion','wrist_speed','separation','scale','shape_change',
            'z_change','z_correction','xy_correction','wrist_offset','hand_size','bend']


def predict(left,right,image,aspect,pose,side,*,max_gap=3):
    """No world measurements inside the missing interval are accessible here."""
    n = len(image)-2
    t = np.arange(1,n+1)[:,None]/(n+1)
    base = estimate(left,right,image,aspect,'guided',max_gap=max_gap)
    # Regress centred local depth on relative image depth at both boundaries.
    z = image[...,2].astype(float)
    z -= z.mean(1,keepdims=True)
    metric = np.stack([left,right])[:,:,2]
    metric = metric-metric.mean(1,keepdims=True)
    anchors = z[[0,-1]]
    slope = (anchors*metric).sum()/max((anchors**2).sum(),1e-9)
    residual = z[1:-1] - (1-t)*z[0] - t*z[-1]
    guided = base.copy()
    guided[...,2] += .5*np.clip(residual*max(0.,slope),-.025,.025)
    scale = np.array([aspect,1.])
    span = norm((pose[:,11,:2]-pose[:,12,:2])*scale).clip(.05)
    wrist = pose[:,15+side,:2]*scale
    hand = image[:,:,:2]*scale
    xy = (1-t[...,None])*left[:,:2]+t[...,None]*right[:,:2]
    x = [n,norm(left-right).mean()*1000,(norm(np.diff(wrist,axis=0))/span[1:]).max(),
         (norm((pose[:,15,:2]-pose[:,16,:2])*scale)/span).min(),span.mean(),
         norm((left-left[0])-(right-right[0])).mean()*1000,
         np.abs(left[:,2]-right[:,2]).mean()*1000,
         np.abs(guided[...,2]-base[...,2]).mean()*1000,norm(base[...,:2]-xy).mean()*1000,
         (norm(hand[:,0]-wrist)/span).max(),(norm(hand-hand[:,:1]).max(1)/span).mean(),
         (norm(np.diff(wrist,n=2,axis=0))/span[1:-1]).max()]
    return np.asarray(x),np.stack([base,guided])


def collect():
    DEST.mkdir(exist_ok=True)
    rows = json.loads((OUT/'manifest.json').read_bytes())['rows'][:3000]
    assert all(r['split']=='train' for r in rows)
    wanted = {r['video_id']:r['signer'] for r in rows}
    rng = np.random.default_rng(42)
    records = []
    proposals = []
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids,off,p,m,w,h,x,y = [z[k] for k in ('video_id','offsets','pose','masks','width','height','h0','h1')]
        for i,uid in enumerate(ids.tolist()):
            if uid not in wanted:
                continue
            signer = wanted.pop(uid)
            sl = slice(*off[i:i+2])
            pose,mask = p[sl],m[sl].astype(bool)
            aspect = w[i]/h[i]
            old = np.stack((x[sl],y[sl]),1)
            with np.load(OUT/'clips'/f'{uid}.npz') as z:
                im,world,seen = z['image_xyz'],z['world_xyz'],z['present']
            def apply(v):
                return fuse(old,mask[:,:2],np.where(v[...,None,None],im,0),
                            np.where(v[...,None,None],world,0),v,pose,mask[:,2],aspect)
            a = apply(seen)

            def add(track,l,b,s,kind):
                u = track['world_xyz'][[l-1,b],s]
                feat,pred = predict(*u,track['image_xyz'][l-1:b+1,s],aspect,pose[l-1:b+1],s)
                if kind=='real':
                    scores = np.full((2,3),np.nan)
                    proposals.append(np.pad(pred,((0,0),(0,3-b+l),(0,0),(0,0))))
                else:
                    diff = (pred-a['world_xyz'][l:b,s])*1000
                    err = norm(diff).mean(2)
                    scores = np.stack([err.mean(1),err.max(1),np.abs(diff[...,2]).mean((1,2))],1)
                records.append((uid,signer,l,s,kind,feat,scores))

            for l,b,s in gaps(a):
                add(a,l,b,s,'real')
            trusted = a['pose_supported'] & a['world_present']
            for s in (0,1):
                for n in (1,2,3):
                    if len(seen)<n+2:
                        continue
                    starts = np.flatnonzero(np.convolve(trusted[:,s],np.ones(n+2),'valid')==n+2)+1
                    if not len(starts):
                        continue
                    random_start = int(rng.choice(starts))
                    # Include a fast one-frame event, selected without the hidden world target.
                    motion = norm(a['world_xyz'][starts-1,s]-a['world_xyz'][starts+n,s]).mean(1)
                    picks = [(random_start,'random')]
                    if n==1 and starts[motion.argmax()]!=random_start:
                        picks.append((int(starts[motion.argmax()]),'fast'))
                    for l,kind in picks:
                        b = l+n
                        v = seen.copy()
                        v[np.arange(l,b),a['new_index'][l:b,s]] = False
                        trial = apply(v)
                        if (trial['source'][l:b,s]==2).all():
                            add(trial,l,b,s,kind)
    assert not wanted
    cols = dict(zip(('uid','signer','start','side','kind','x','errors'),map(np.asarray,zip(*records))))
    assert np.isfinite(cols['x']).all()
    np.savez_compressed(DEST/'controls.npz',**cols,proposals=np.asarray(proposals))
    print(np.unique(cols['kind'],return_counts=True))


if __name__=='__main__':
    collect()
