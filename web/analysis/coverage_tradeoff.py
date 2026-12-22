"""Explore frozen R2 thresholds and a two-model gate. Train split only."""
import json
import numpy as np
from analysis.loss_extended import DEST
from analysis.world_risk import fit
from catboost import CatBoostClassifier
from preprocessing.extract_pairs import OUT,DATA
from preprocessing.detection_fusion import fuse
from preprocessing.world_fill import gaps
from analysis.world_controls import predict
from sklearn.model_selection import GroupKFold

ROOT = OUT/'coverage-v1'


def real_inputs():
    rows = json.loads((DATA/'series-d/train.json').read_bytes())
    lookup = {r['video_id']:r['signer'] for r in rows if r['fusion_frames']>=r['new_frames']}
    features = []
    for file in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(file) as z:
            ids,off,p,m,w,h,x,y = [z[k] for k in ('video_id','offsets','pose','masks','width','height','h0','h1')]
        for i,uid in enumerate(ids.tolist()):
            if uid not in lookup:
                continue
            sl = slice(*off[i:i+2])
            pose,mask = p[sl],m[sl].astype(bool)
            aspect = w[i]/h[i]
            old = np.stack((x[sl],y[sl]),1)
            with np.load(OUT/'clips'/f'{uid}.npz') as z:
                seen = z['present']
                if not (seen.sum(1)<mask[:,:2].sum(1)).any():
                    continue
                a = fuse(old,mask[:,:2],z['image_xyz'],z['world_xyz'],seen,pose,mask[:,2],aspect)
            for l,b,s in gaps(a):
                feat,_ = predict(*a['world_xyz'][[l-1,b],s],a['image_xyz'][l-1:b+1,s],aspect,pose[l-1:b+1],s)
                features.append((uid,lookup[uid],l,s,feat))
    cols = dict(zip(('uid','signer','start','side','x'),map(np.asarray,zip(*features))))
    assert cols['x'][:,0].sum()==1677
    np.savez_compressed(ROOT/'real.npz',**cols)


def run():
    ROOT.mkdir(exist_ok=True)
    if not (ROOT/'real.npz').exists():
        real_inputs()
    with np.load(ROOT/'real.npz') as z:
        real,rs,uid = [z[k] for k in ('x','signer','uid')]
    keys = ['uid','signer','kind','start','side','length','x','e']
    with np.load(DEST/'synthetic.npz') as a,np.load(DEST/'damaged.npz') as b:
        ids,s,kind,start,side,length,x,e = [np.concatenate([a[k],b[k]]) for k in keys]
    first = np.unique(np.column_stack([ids,start.astype(str),side.astype(str),length.astype(str)]),
                      axis=0,return_index=True)[1]
    y = e[:,-1,1]>10
    scores = np.full((2,len(s)),np.nan)
    natural = np.full((2,len(real)),np.nan)
    for tr,te in GroupKFold(5).split(x,groups=s):
        for j,keep in enumerate((kind=='random',kind!='video')):
            idx = np.intersect1d(first,tr)
            idx = idx[keep[idx]]
            model = fit(x[idx],y[idx].astype(int))
            scores[j,te] = model.predict_proba(x[te],thread_count=2)[:,1]
            sel = np.isin(rs,np.unique(s[te]))
            natural[j,sel] = model.predict_proba(real[sel],thread_count=2)[:,1]
    for j,keep in enumerate((kind=='random',kind!='video')):
        sel = ~np.isfinite(natural[j])
        if sel.any():
            idx = first[keep[first]]
            natural[j,sel] = fit(x[idx],y[idx].astype(int)).predict_proba(real[sel],thread_count=2)[:,1]
    assert np.isfinite(natural).all() and np.isfinite(scores).all()
    np.savez_compressed(ROOT/'scores.npz',natural=natural,controls=scores)
    full = np.stack([CatBoostClassifier().load_model(str(DEST/f'risk_{name}.cbm')).predict_proba(
        real,thread_count=2)[:,1] for name in ('random','random_model')])
    assert real[full[1]<=.1,0].sum()==116
    masks = {'base':full[1]<=.1,'extension':(full[1]<=.1)|(full[0]<=.1),
             'bounded':(full[1]<=.1)|((full[0]<=.1)&(full[1]<=.15))}
    with np.load(ROOT/'real.npz') as z:
        np.savez_compressed(ROOT/'proposals.npz',uid=uid,start=z['start'],side=z['side'],
                            length=real[:,0].astype(int),r1=full[0],r2=full[1],**masks)
    report = {}
    for gate,score,risk in [('R2',scores[1],natural[1]),('mean',scores.mean(0),natural.mean(0)),
                            ('R1',scores[0],natural[0]),('extension',scores[0],natural[0]),('bounded',scores[0],natural[0])]:
        for limit in [.1,.125,.15,.175,.2,.25]:
            allow = risk<=limit
            frozen = {'R1':full[0],'R2':full[1],'mean':full.mean(0),'extension':full[0],'bounded':full[0]}[gate]<=limit
            if gate=='bounded':
                allow &= natural[1]<=.15
                frozen &= full[1]<=.15
            if gate in ('extension','bounded'):
                allow |= natural[1]<=.1
                frozen |= full[1]<=.1
            result = dict(frozen_frames=int(real[frozen,0].sum()),real_frames=int(real[allow,0].sum()),real_clips=len(set(uid[allow])),real_intervals=int(allow.sum()))
            for k in ('random','model','video'):
                sel = (kind==k)&(score<=limit)
                base = (kind==k)&(scores[1]<=.1)
                if gate=='bounded':
                    sel &= scores[1]<=.15
                if gate in ('extension','bounded'):
                    sel |= base
                added = sel & ~base
                result[k] = dict(n=int(sel.sum()),bad=int(y[sel].sum()),rate=float(y[sel].mean()),
                                 extra=int(added.sum()),extra_bad=int(y[added].sum()))
                if k=='video':
                    _,group = np.unique(s[kind==k],return_inverse=True)
                    counts = np.random.default_rng(581).multinomial(group.max()+1,np.ones(group.max()+1)/(group.max()+1),5000)
                    def rates(mask):
                        den = counts@np.bincount(group,weights=mask[kind==k])
                        num = counts@np.bincount(group,weights=(mask&y)[kind==k])
                        return num/den
                    result[k]['delta_ci'] = np.percentile(rates(sel)-rates(base),[2.5,97.5]).tolist()
            report[f'{gate}_{limit}'] = result
            print(gate,limit,result['real_frames'],result['video'],round(result['model']['rate'],4))
    (ROOT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
