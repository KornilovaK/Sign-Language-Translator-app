"""Evaluate fusion on the fixed 3000 train clips. Keep decisions separate from raw data."""
from collections import Counter
import json
import numpy as np
from preprocessing.extract_pairs import DATA, OUT
from preprocessing.detection_fusion import fuse,norm


def run():
    rows = json.loads((OUT/'manifest.json').read_bytes())['rows'][:3000]
    assert all(r['split']=='train' for r in rows)
    wanted = {r['video_id'] for r in rows}
    dest = OUT/'fusion-v1'
    dest.mkdir(exist_ok=True)
    stats = Counter()
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids,off,p,m,w,h,x,y = [z[k] for k in ('video_id','offsets','pose','masks','width','height','h0','h1')]
        for i,uid in enumerate(ids.tolist()):
            if uid not in wanted:
                continue
            wanted.remove(uid)
            sl = slice(*off[i:i+2])
            pose,mask = p[sl],m[sl].astype(bool)
            aspect = w[i]/h[i]
            old = np.stack((x[sl],y[sl]),1)
            with np.load(OUT/'clips'/f'{uid}.npz') as z:
                image,world,seen = z['image_xyz'],z['world_xyz'],z['present']
            def apply(v):
                return fuse(old,mask[:,:2],image,world,v,pose,mask[:,2],aspect)
            a = apply(seen)
            added = a['source']==2
            assert a['world_present'].sum()==seen.sum() and not a['world_xyz'][added].any()
            stats.update(clips=1,frames=len(mask),old=int(mask[:,:2].sum()),new=int(seen.sum()),
                         additional=int(added.sum()),affected=int(added.any()),
                         opportunities=int(np.maximum(mask[:,:2].sum(1)-seen.sum(1),0).sum()),
                         uncertain=int((a['present'] & ~a['pose_supported']).sum()))
            # Compact provenance only. Full arrays can be reconstructed by fuse().
            np.savez_compressed(dest/f'{uid}.npz',**{k:a[k] for k in
                ('source','new_index','old_index','pose_supported')})
            # Withhold non-overlapping observations, including re-assignment of remaining hands.
            t,s = np.nonzero(a['pose_supported'] & a['world_present'])
            keep = (t%6==2) & (s==(t//6)%2)
            t,s = t[keep],s[keep]
            if not len(t):
                continue
            hidden = seen.copy()
            hidden[t,a['new_index'][t,s]] = False
            trial = apply(hidden)
            ok = trial['source'][t,s]==2
            scale = [aspect,1]
            span = norm((pose[t,11,:2]-pose[t,12,:2])*scale)
            error = norm((trial['image_xyz'][t,s,:,:2]-a['image_xyz'][t,s,:,:2])*scale).mean(1)/span
            stats.update(hidden=len(t),accepted=int(ok.sum()),agree=int((ok & (error<=.05)).sum()))
    assert not wanted
    (dest/'report.json').write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=='__main__':
    run()
