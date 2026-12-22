"""Hide paired detections before fusion. Compare whole gaps on train only."""
from collections import Counter
import json
import numpy as np
from preprocessing.extract_pairs import DATA,OUT
from preprocessing.detection_fusion import fuse
from preprocessing.world_fill import estimate,fill,gaps
from analysis.world_recovery import recover,errors
from analysis.adaptive_report import bootstrap

METHODS = ('linear','kalman','bone','guided')
METRICS = ('mpjpe_mm','worst_mm','tips_mm','pck10','bone_mm','relative_mm')


def run():
    rows = json.loads((OUT/'manifest.json').read_bytes())['rows'][:3000]
    assert all(r['split']=='train' for r in rows)
    wanted = {r['video_id']:r['signer'] for r in rows}
    dest = OUT/'world-fill-v1'
    dest.mkdir(exist_ok=True)
    stats = Counter()
    trials = []
    rng = np.random.default_rng(42)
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
            restored,proposed = fill(a,aspect,method='guided',max_motion_mm=np.inf)
            shift = np.full(seen.shape,np.inf)
            for l,b,s in gaps(a):
                left,right = a['world_xyz'][[l-1,b],s]
                shift[l:b,s] = np.linalg.norm(left-right,axis=1).mean()*1000
            added = proposed & (shift<=10)
            for limit in (10,15,20,30):
                stats[f'accepted_mm_{limit}'] += int((proposed & (shift<=limit)).sum())
            stats.update(real=int((a['source']==2).sum()),filled=int(added.sum()),
                         clips=int(added.any()))
            for l,b,s in gaps(a):
                stats[f'real_{b-l}']+=1
                stats[f'filled_{b-l}']+=int(added[l,s])
            t,k = np.nonzero(proposed)
            np.savez_compressed(dest/f'{uid}.npz',frame=t,side=k,world_xyz=restored[t,k],
                                accepted=added[t,k],motion_mm=shift[t,k])
            trusted = a['pose_supported'] & a['world_present']
            for s in (0,1):
                for n in (1,2,3):
                    if len(seen)<n+2:
                        continue
                    starts = np.flatnonzero(np.convolve(trusted[:,s],np.ones(n+2),'valid')==n+2)+1
                    if not len(starts):
                        continue
                    l = int(rng.choice(starts))
                    b = l+n
                    stats[f'hidden_{n}']+=1
                    v = seen.copy()
                    v[np.arange(l,b),a['new_index'][l:b,s]] = False
                    trial = apply(v)
                    if not (trial['source'][l:b,s]==2).all():
                        continue
                    ref = a['world_xyz'][l:b,s]
                    # Do not use other imputed world points for the longer context.
                    wide = l>=2 and b+1<len(v) and trusted[[l-2,b+1],s].all()
                    r = 2 if wide else 1
                    u = trial['world_xyz'][l-r:l,s]
                    z = trial['world_xyz'][b:b+r,s]
                    motion = np.linalg.norm(u[-1]-z[0],axis=1).mean()*1000
                    predictions = [recover(u,z,n,method) for method in METHODS[:3]]
                    predictions.append(estimate(u[-1],z[0],trial['image_xyz'][l-1:b+1,s],aspect,'guided'))
                    trials.append((signer,n,motion,[errors(q,ref) for q in predictions]))
    assert not wanted
    signer,length,motion,e = map(np.asarray,zip(*trials))
    report = dict(counts=stats,signers=len(np.unique(signer)))
    for name,idx in [('all',motion>=0),('filtered',motion<=10),
                     *[(f'mm_{v}',motion<=v) for v in (15,20,30)],
                     *[(str(n),length==n) for n in (1,2,3)]]:
        ci = bootstrap(signer[idx])
        sub = dict(n=int(idx.sum()))
        for j,method in enumerate(METHODS):
            vals = e[idx,j]
            sub[method] = {k:ci(v) for k,v in zip(METRICS,vals.T)}
            sub[method]['delta_linear'] = ci(vals[:,0]-e[idx,0,0])
            sub[method]['all_frames_under10'] = ci(vals[:,1]<=10)
        report[name] = sub
    (dest/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(stats)
    for key in ['all','filtered','1','2','3']:
        print(key,report[key]['n'],[round(report[key][k]['mpjpe_mm'][0],3) for k in METHODS])


if __name__=='__main__':
    run()
