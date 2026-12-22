"""Conditional onset of detector dropout, using old image tracks and Pose only."""
import json
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from analysis.loss_video import DEST,sample,MODES
from preprocessing.extract_pairs import DATA,OUT
from preprocessing.detection_fusion import align,norm

FEATURES = ['speed','separation','hand_size','shape_motion','pose_offset','span',
            'face_distance','border','wrist_y','finger_spread','arm_length','finger_speed']


def features(old,p,scale,span):
    a = old[...,:2]*scale
    w = p[:,15:17,:2]*scale
    local = a-a[:,:,:1]
    def change(z):
        return norm(np.diff(z,axis=0,prepend=z[:1]))
    def both(z):
        return np.repeat(z[:,None],2,axis=1)
    x = [change(w),both(norm(w[:,0]-w[:,1])),norm(local).max(2),
         change(local).mean(2),norm(a[:,:,0]-w),both(span),
         norm(w-p[:,0,None,:2]*scale),np.minimum(a,scale-a).min((2,3)),w[:,:,1],
         norm(local[:,:,4]-local[:,:,20]),norm(w-p[:,13:15,:2]*scale),
         change(a[:,:,4::4]).mean(2)]
    return np.stack([v if i==5 else v/span[:,None] for i,v in enumerate(x)],axis=-1)


def collect():
    DEST.mkdir(exist_ok=True)
    rows = json.loads((OUT/'manifest.json').read_bytes())['rows'][:3000]
    assert all(r['split']=='train' for r in rows)
    wanted = {r['video_id']:r['signer'] for r in rows if r['label']!='no_event'}
    records = []
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids,off,p,m,w,h,x,y = [z[k] for k in ('video_id','offsets','pose','masks','width','height','h0','h1')]
        for i,uid in enumerate(ids.tolist()):
            if uid not in wanted:
                continue
            signer = wanted.pop(uid)
            sl = slice(*off[i:i+2])
            pose,mask = p[sl],m[sl].astype(bool)
            scale = np.array([w[i]/h[i],1.])
            span = norm((pose[:,11,:2]-pose[:,12,:2])*scale)
            valid = mask[:,2] & (span>.05)
            span = span.clip(.05)
            old = np.stack((x[sl],y[sl]),1)
            order,_,anchor = align(old,mask[:,:2],pose,valid,scale,span)
            old = old[np.arange(len(pose))[:,None],order]
            with np.load(OUT/'clips'/f'{uid}.npz') as z:
                _,seen,conf = align(z['image_xyz'],z['present'],pose,valid,scale,span)
            records.append((uid,signer,pose[:,15:17,:2],scale,span,valid,anchor,seen,conf,
                            features(old,pose,scale,span)))
    assert not wanted
    fields = list(zip(*records))
    np.savez_compressed(DEST/'tracks.npz',uid=fields[0],signer=fields[1],
                        off=np.cumsum([0]+list(map(len,fields[2]))),scale=fields[3],
                        **{k:np.concatenate(fields[j]) for j,k in
                           [(2,'wrist'),(4,'span'),(5,'valid'),(6,'anchor'),(7,'seen'),(8,'conf'),(9,'x')]})


def onset(anchor,seen,conf):
    # Exclude identity ambiguity: when one slot disappears, any remaining slot
    # must still be confidently assigned. A newly absent hand is not an onset.
    eligible = anchor & (~seen | conf).all(1)[:,None]
    eligible[0] = False
    eligible[1:] &= anchor[:-1] & conf[:-1]
    return eligible


def train():
    with np.load(DEST/'tracks.npz') as z:
        uid,s,off,anchor,seen,conf,x = [z[k] for k in ('uid','signer','off','anchor','seen','conf','x')]
    eligible = np.concatenate([onset(anchor[l:b],seen[l:b],conf[l:b]) for l,b in zip(off,off[1:])])
    groups = np.repeat(s,np.diff(off))
    X = x[eligible]
    y = (~seen)[eligible]
    g = np.broadcast_to(groups[:,None],eligible.shape)[eligible]
    score = np.full(len(X),np.nan)
    def fit(a):
        model = CatBoostClassifier(iterations=125,depth=5,learning_rate=.09,thread_count=2,
                                   random_seed=581,allow_writing_files=False,verbose=False)
        return model.fit(X[a],y[a].astype(int))
    for a,b in GroupKFold(5).split(X,groups=g):
        assert not set(g[a]) & set(g[b])
        score[b] = fit(a).predict_proba(X[b],thread_count=2)[:,1]
    model = fit(slice(None))
    model.save_model(str(DEST/'onset.cbm'))
    risk = np.full(eligible.shape,np.nan)
    risk[eligible] = score
    np.save(DEST/'oof.npy',risk)
    report = dict(features=FEATURES,clips=len(uid),signers=len(np.unique(g)),n=len(y),
                  losses=int(y.sum()),rate=float(y.mean()),auc=roc_auc_score(y,score),
                  ap=average_precision_score(y,score),brier=brier_score_loss(y,score),
                  constant=float(y.mean()*(1-y.mean())),mean=float(score.mean()),
                  top_decile=float(y[score>=np.quantile(score,.9)].mean()),
                  importance=dict(zip(FEATURES,model.feature_importances_.tolist())))
    print(report)
    (DEST/'model.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    collect()
    train()
