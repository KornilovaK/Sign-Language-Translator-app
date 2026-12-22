"""Compare recovery on equal inputs. Replay masks only, always using clean anchors."""
from collections import Counter
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,brier_score_loss,average_precision_score
from analysis.loss_extended import jobs,DEST
from analysis.loss_model import DEST as OLD,MODES,sample,align,onset,DATA,OUT
from analysis.loss_compare import events
from analysis.world_controls import predict,FEATURES
from analysis.world_recovery import recover,errors
from analysis.world_risk import fit
from preprocessing.detection_fusion import fuse
from analysis.adaptive_report import bootstrap

METHODS = ['linear','kalman','bone','guided','adaptive']
KINDS = ['random','model','video']
BASE = [(r['video_id'],MODES[i%3]) for i,r in enumerate(sample())]


def video_events(uid,sl,pose,scale,tracks,mode):
    anchor,seen,conf,span,valid = [tracks[k][sl] for k in ('anchor','seen','conf','span','valid')]
    path = OLD if mode in MODES else DEST
    with np.load(path/f'{uid}-{mode}.npz') as z:
        _,dv,dc = align(z['wrist'][:,:,None,:],z['seen'],pose,valid,scale,span)
    ok = onset(anchor,seen,conf) & conf & onset(anchor,dv,dc)
    return list(events(ok,dv,dc,anchor,conf))


def candidates(risk,conf,rng,weighted):
    # One candidate per available hand and duration, with independently weighted starts.
    for s in range(2):
        for n in (1,2,3):
            if len(conf)<n+2:
                continue
            starts = np.flatnonzero(np.convolve(conf[:,s],np.ones(n+2),'valid')==n+2)+1
            starts = starts[np.isfinite(risk[starts,s])]
            if len(starts):
                prob = risk[starts,s]
                odds = prob/(1-prob)
                yield int(rng.choice(starts,p=odds/odds.sum() if weighted else None)),s,n


def evaluate(a,trial,l,s,n,aspect,pose):
    b = l+n
    if not (trial['source'][l:b,s]==2).all():
        return None
    good = trial['pose_supported'][:,s] & trial['world_present'][:,s]
    r = 2 if l>=2 and b+1<len(good) and good[l-2] and good[b+1] else 1
    u,v = trial['world_xyz'][l-r:l,s],trial['world_xyz'][b:b+r,s]
    feat,pred = predict(u[-1],v[0],trial['image_xyz'][l-1:b+1,s],aspect,pose[l-1:b+1],s)
    guesses = [recover(u,v,n,k) for k in METHODS[:3]] + [pred[0],pred[int(feat[1]>=15)]]
    ref = a['world_xyz'][l:b,s]
    return feat,np.stack([errors(q,ref) for q in guesses])


def collect(video):
    with np.load(OLD/'tracks.npz') as z:
        tracks = {k:z[k] for k in ('uid','off','anchor','seen','conf','span','valid','signer')}
    mapping = dict(BASE+jobs())
    assert len(mapping)==700
    index = {u:j for j,u in enumerate(tracks['uid']) if not video or u in mapping}
    risk = np.load(OLD/'oof.npy')
    rng = np.random.default_rng(85)
    counts = Counter()
    records = []
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids,off,p,m,w,h,x,y = [z[k] for k in ('video_id','offsets','pose','masks','width','height','h0','h1')]
        for i,uid in enumerate(ids.tolist()):
            if uid not in index:
                continue
            j = index.pop(uid)
            sl = slice(*off[i:i+2])
            ts = slice(*tracks['off'][j:j+2])
            pose,mask = p[sl],m[sl].astype(bool)
            aspect = w[i]/h[i]
            old = np.stack((x[sl],y[sl]),1)
            with np.load(OUT/'clips'/f'{uid}.npz') as z:
                im,world,seen = z['image_xyz'],z['world_xyz'],z['present']
            def apply(v):
                return fuse(old,mask[:,:2],np.where(v[...,None,None],im,0),
                            np.where(v[...,None,None],world,0),v,pose,mask[:,2],aspect)
            a = apply(seen)
            conf = tracks['conf'][ts]
            assert np.array_equal(conf,a['pose_supported'] & a['world_present'])
            for kind in (['video'] if video else KINDS[:2]):
                mode = mapping[uid] if video else kind
                starts = (video_events(uid,ts,pose,np.array([aspect,1.]),tracks,mode)
                          if video else candidates(risk[ts],conf,rng,kind=='model'))
                for l,s,n in starts:
                    counts[mode+'_events']+=1
                    if not 1<=n<=3 or l<1 or l+n>=len(conf) or not conf[l-1:l+n+1,s].all():
                        continue
                    counts[mode+'_eligible']+=1
                    v = seen.copy()
                    v[np.arange(l,l+n),a['new_index'][l:l+n,s]] = False
                    result = evaluate(a,apply(v),l,s,n,aspect,pose)
                    if result is not None:
                        counts[mode+'_accepted']+=1
                        records.append((uid,tracks['signer'][j],kind,mode,l,s,n,*result))
    assert not index
    name = 'damaged' if video else 'synthetic'
    cols = dict(zip(('uid','signer','kind','mode','start','side','length','x','e'),map(np.asarray,zip(*records))))
    np.savez_compressed(DEST/f'{name}.npz',**cols)
    (DEST/f'{name}.json').write_text(json.dumps(counts,indent=2))
    print(counts,flush=True)


if __name__=='__main__':
    import sys
    collect('--video' in sys.argv)
