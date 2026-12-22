"""Build a shared frame store for seven paired v2 experiments."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
from catboost import CatBoostClassifier
from preprocessing.extract_pairs import DATA,OUT
from preprocessing.full_slovo_features import build_features,standardize
from preprocessing.detection_fusion import fuse
from preprocessing.world_fill import gaps
from analysis.world_controls import predict,FEATURES
from signscope.tracking import track

BASE = DATA/'balanced-v2/prepared'
DEST = DATA/'series-d'
MODEL = OUT/'loss-v2/risk_random_model.cbm'
PARTS = ('train','val','test')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run():
    cfg = json.loads((BASE/'config.json').read_bytes())
    model = CatBoostClassifier().load_model(str(MODEL))
    assert len(model.feature_names_)==len(FEATURES)
    DEST.mkdir(exist_ok=True)
    rows,offsets,lookup,arrays = {},{},{},{}
    totals = {part:Counter() for part in PARTS}
    owners = {}
    with np.load(BASE/'stats.npz') as z:
        mean,std = z['mean'],z['std']
    files = ['stats.npz','train_aspects.json']
    for part in PARTS:
        rows[part] = json.loads((BASE/f'{part}.json').read_bytes())
        offsets[part] = np.load(BASE/f'{part}_offsets.npy')
        n = int(offsets[part][-1])
        files.extend([part+'.npy',part+'_offsets.npy'])
        for j,r in enumerate(rows[part]):
            assert owners.setdefault(r['signer'],part)==part
            assert r['video_id'] not in lookup
            lookup[r['video_id']] = (part,j)
        arrays[part] = [np.lib.format.open_memmap(DEST/f'{part}_{k}.npy','w+',dt,(n,d))
                        for k,dt,d in [('fused','f4',225),('world','f4',126),('flags','u1',5)]]
    assert len(lookup)==20400
    for name in files:
        if name in cfg['hashes'] and digest(BASE/name)!=cfg['hashes'][name]:
            raise ValueError(name)
        shutil.copyfile(BASE/name,DEST/name)
    inputs,locations = [],[]
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids,off,p,m,w,h,x,y = [z[k] for k in ('video_id','offsets','pose','masks','width','height','h0','h1')]
        for i,uid in enumerate(ids.tolist()):
            part,j = lookup.pop(uid)
            row = rows[part][j]
            sl = slice(*off[i:i+2])
            l,b = offsets[part][j:j+2]
            pose,mask = p[sl],m[sl].astype(bool)
            aspect = w[i]/h[i]
            old = np.stack((x[sl],y[sl]),1)
            with np.load(OUT/'clips'/f'{uid}.npz') as z:
                assert z['uid'].item()==uid and len(pose)==b-l==row['frames']==len(z['present'])
                a = fuse(old,mask[:,:2],z['image_xyz'],z['world_xyz'],z['present'],pose,mask[:,2],aspect)
            src = a['source']
            visible = a['present']
            masks = np.column_stack([visible,mask[:,2]])
            swap = track(a['image_xyz'],pose,masks,aspect)
            raw,valid = build_features(a['image_xyz'],pose,masks,w[i],h[i])
            fused,world,flags = arrays[part]
            fused[l:b] = standardize(raw,valid,mean,std)
            xyz = a['world_xyz'].copy()
            flags[l:b,:2] = src
            flags[l:b,2:4] = 0
            flags[l:b,4] = swap
            for start,end,s in gaps(a):
                feat,pred = predict(*xyz[[start-1,end],s],a['image_xyz'][start-1:end+1,s],
                                    aspect,pose[start-1:end+1],s)
                inputs.append(feat)
                locations.append((part,int(l+start),int(l+end),s))
                xyz[start:end,s] = pred[int(feat[1]>=15)]
            assert np.isfinite(xyz).all() and np.isfinite(fused[l:b]).all()
            assert np.array_equal(xyz.any((2,3)),visible)
            world[l:b] = xyz.reshape(len(xyz),126)
            row['new_frames'] = int((src==1).any(1).sum())
            row['fusion_frames'] = int(visible.any(1).sum())
            totals[part].update(clips=1,frames=len(src),old=int(mask[:,:2].sum()),
                new=int((src==1).sum()),added=int((src==2).sum()),swaps=int(swap.sum()),
                changed_clips=int(swap.any()),added_clips=int((src==2).any()))
        print('remaining',len(lookup),flush=True)
    assert not lookup
    risks = model.predict_proba(np.asarray(inputs),thread_count=2)[:,1]
    for (part,l,b,s),risk in zip(locations,risks):
        if risk<=.1:
            arrays[part][2][l:b,2+s] = 1
            totals[part]['accepted'] += b-l
    for part in PARTS:
        for arr in arrays[part]:
            arr.flush()
        (DEST/f'{part}.json').write_text(json.dumps(rows[part],ensure_ascii=False),encoding='utf8')
    cfg.update(series='D-v1',risk_sha256=digest(MODEL),risk_limit=.1,motion_mm=15,
               totals=totals,features=FEATURES,hashes={})
    cfg['hashes'] = {f.name:digest(f) for f in sorted(DEST.iterdir()) if f.name!='config.json'}
    (DEST/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
    print(totals)


if __name__=='__main__':
    run()
