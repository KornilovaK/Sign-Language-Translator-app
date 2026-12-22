"""Validate paired detections, compare counts on matching frames and check fallback XY."""
import argparse
from collections import Counter, defaultdict
import json
import numpy as np
from preprocessing.extract_pairs import DATA, OUT
from analysis.natural_gaps import RESULT, prepare


def validate(path, row):
    n = row['frames']
    with np.load(path,allow_pickle=False) as z:
        mask = z['present']
        image,world = z['image_xyz'],z['world_xyz']
        side,score = z['detector_right'],z['handedness_score']
        t = z['timestamp_ms']
        if not (z['uid'].item()==row['video_id'] and not z['mirrored'].item()
                and z['width']>0 and z['height']>0 and z['source_fps']>0
                and t.shape==(n,) and t[0]==0 and (np.diff(t)>0).all()
                and mask.shape==side.shape==score.shape==(n,2) and mask.dtype==bool
                and (side[~mask]==-1).all() and np.isin(side[mask],[0,1]).all()
                and (score[~mask]==0).all() and ((score>=0)&(score<=1)).all()):
            raise ValueError(path)
        for a in (image,world):
            if not (a.shape==(n,2,21,3) and np.isfinite(a).all()
                    and not a[~mask].any() and a[mask].any(axis=(1,2)).all()):
                raise ValueError(path)
    return image,mask


def check(parts,image,mask,pose,aspect,pose_valid):
    # Independent assignment to Pose slots. Ambiguous matches are left unverified.
    valid,_,hands,w,seen,span = prepare(image,pose,np.column_stack([mask,pose_valid]),aspect)
    for part in parts:
        errors = []
        for j,pt in enumerate(part['xy'],part['t']):
            k = part['side']
            if not valid[j] or not seen[j,k]:
                continue
            d = np.linalg.norm(hands[j,k,0]-w[j],axis=1)/span[j]
            if d[k]>.25 or d[k]+.04>=d[1-k]:
                continue
            errors.append(float(np.linalg.norm(hands[j,k]-pt,axis=-1).mean()/span[j]))
        yield errors


def run(full=False,partial=False):
    rows = json.loads((OUT/'manifest.json').read_bytes())['rows']
    if not full:
        rows = rows[:3000]
        assert all(r['split']=='train' for r in rows)
    lookup = {r['video_id']:r for r in rows}
    extras = defaultdict(list)
    if (RESULT/'fallback.json').exists():
        for r in json.loads((RESULT/'fallback.json').read_bytes()):
            extras[r['uid']].append(r)
    counts = Counter()
    matched = defaultdict(Counter)
    matrix = np.zeros((3,3),int)
    for f in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(f) as z:
            ids = z['video_id'].tolist()
            if not lookup.keys() & set(ids):
                continue
            off,m,p,width,height = [z[k] for k in ('offsets','masks','pose','width','height')]
        for i,u in enumerate(ids):
            if u not in lookup:
                continue
            path = OUT/'clips'/f'{u}.npz'
            if partial and not path.exists():
                continue
            image,mask = validate(path,lookup.pop(u))
            sl = slice(*off[i:i+2])
            old = m[sl,:2].astype(bool).sum(1)
            new = mask.sum(1)
            assert len(old)==len(new)
            np.add.at(matrix,(old,new),1)
            counts.update(clips=1,frames=len(mask),bytes=path.stat().st_size,
                          hands=int(mask.sum()),empty=int(not mask.any()))
            for r in extras[u]:
                group = matched['accepted' if r['risk']<=.05 else 'refused']
                errors = [e for part in check(r['parts'],image,mask,p[sl],width[i]/height[i],m[sl,2].astype(bool)) for e in part]
                n = sum(len(part['xy']) for part in r['parts'])
                group.update(gaps=1,points=n,matched=len(errors),complete=int(len(errors)==n),
                             consistent=int(len(errors)==n and max(errors)<=.05))
    if lookup and not partial:
        raise ValueError(f'{len(lookup)} missing')
    report = dict(counts=counts,old_by_new=matrix.tolist(),additional=matched,missing=len(lookup))
    name = 'partial' if partial else 'full' if full else 'pilot'
    (OUT/f'audit_{name}.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    run(args.all,args.partial)
