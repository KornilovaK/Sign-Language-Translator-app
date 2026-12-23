"""Local Slovo preprocessing. Run from prepare_slovo.ipynb."""
import os
import json
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from preprocessing.full_slovo_features import coherent_augment, build_features, standardize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/slovo-full-study'
VERSION = os.environ.get('SLOVO_SPLIT','v1')
if VERSION not in ('v1','v2'):
    raise ValueError('SLOVO_SPLIT must be v1 or v2')
OUT = DATA/'prepared' if VERSION=='v1' else DATA/'balanced-v2/prepared'
SERIES_D = os.environ.get('SLOVO_D','')
if SERIES_D:
    if SERIES_D not in ('D0','D1','D2','D3','D4','D5','D6'):
        raise ValueError(SERIES_D)
    OUT = DATA/'series-d'
    if os.getenv('SLOVO_F') and os.getenv('SLOVO_F_STORE'):
        OUT = Path(os.environ['SLOVO_F_STORE']).resolve()
    if os.getenv('SLOVO_G') and os.getenv('SLOVO_G_STORE'):
        OUT = Path(os.environ['SLOVO_G_STORE']).resolve()
    if os.getenv('SLOVO_SSL_STORE'):
        OUT = Path(os.environ['SLOVO_SSL_STORE']).resolve()
PARTS = ('train','val','test')
MERGE = {'веселый':'весёлый','желтый':'жёлтый'}

def read():
    m = json.loads((DATA/'manifest.json').read_text())
    rows = m['samples']
    if VERSION=='v2':
        rows = [r for part in PARTS for r in json.loads((OUT.parent/f'{part}.json').read_bytes())]
    assert len(rows) == len({r['video_id'] for r in rows}) == 20400
    assert all(r['signer_id'] for r in rows)
    for r in rows:
        r['label'] = MERGE.get(r['gloss'],r['gloss'])
    return rows

def split(rows, recompute=False):
    people = sorted({r['signer_id'] for r in rows})
    labels = sorted({r['label'] for r in rows})
    if recompute:
        from preprocessing.optimize_groups import optimize
        mapping = optimize(rows,people,labels)
        for r in rows:
            r['partition'] = mapping[r['signer_id']]
    groups = {k:[] for k in PARTS}
    owners = {}
    by_id = {r['video_id']:r for r in rows}
    for r in rows:
        p = r['partition']
        assert owners.setdefault(r['signer_id'],p) == p
        if r['label']=='no_event':
            parent = by_id[r['video_id'][2:]]
            assert parent['signer_id']==r['signer_id'] and parent['partition']==p
        groups[p].append(r)
    for k, group in groups.items():
        c = Counter(r['label'] for r in group)
        assert set(c)==set(labels)
        print(k,len(group),len({r['signer_id'] for r in group}),'people',len(c),'labels',min(c.values()),'min')
    return groups,labels

def clips(rows):
    lookup = {r['video_id']:r for r in rows}
    seen = set()
    for f in sorted((DATA/'features').glob('*/*.npz')):
        if hashlib.sha256(f.read_bytes()).hexdigest()!=json.loads(f.with_suffix('.json').read_text())['sha256']:
            raise ValueError(f)
        with np.load(f,allow_pickle=False) as z:
            ids,off,h0,h1,pose,m,w,h = [z[k] for k in ('video_id','offsets','h0','h1','pose','masks','width','height')]
            for i,vid in enumerate(ids.tolist()):
                if vid not in lookup: continue
                r = lookup[vid]
                a,b = off[i:i+2]
                assert vid not in seen and b-a==r['num_frames_extracted']
                seen.add(vid)
                yield r,np.stack([h0[a:b],h1[a:b]],1),pose[a:b],m[a:b],int(w[i]),int(h[i])
    assert seen==set(lookup)

def prepare(groups,labels,copies=2,seed=20261220):
    OUT.mkdir(exist_ok=True)
    index = {s:i for i,s in enumerate(labels)}
    rng = np.random.default_rng(seed)
    stats = Counter()
    for part in PARTS:
        rows = groups[part]
        order = []
        arrays = [[] for _ in range(1+copies if part=='train' else 1)]
        total,sq,n = (np.zeros(220,np.float64) for _ in range(3))
        for r,h,p,m,w,height in clips(rows):
            count = int(m[:,:2].any(1).sum())
            if not count: stats[part,r['label']=='no_event']+=1
            order.append(dict(video_id=r['video_id'],signer=r['signer_id'],source=r['gloss'],
                              label=r['label'],target=index[r['label']],hand_frames=count,frames=len(m)))
            for j,buf in enumerate(arrays):
                if j:
                    hh,pp,mm,info = coherent_augment(h,p,m,rng)
                    stats['spatial']+=int(info['affine_applied'])
                    stats['length_changed']+=int(len(mm)!=len(m))
                else:
                    hh,pp,mm=h,p,m
                x,v=build_features(hh,pp,mm,w,height)
                if part=='train' and not j:
                    a=x[:,:220].astype(np.float64)
                    total+=(a*v).sum(0)
                    sq+=(a*a*v).sum(0)
                    n+=v.sum(0)
                assert np.isfinite(x).all()
                buf.append(x)
        if part=='train':
            assert n.min()>0
            mean=total/n
            std=np.sqrt(np.maximum(sq/n-mean**2,1e-6))
            np.savez(OUT/'stats.npz',mean=mean,std=std)
        (OUT/f'{part}.json').write_text(json.dumps(order,ensure_ascii=False))
        for j,buf in enumerate(arrays):
            name=part if not j else f'train_aug{j}'
            offsets=np.cumsum([0]+list(map(len,buf)))
            dest=np.lib.format.open_memmap(OUT/f'{name}.npy','w+',np.float32,(offsets[-1],225))
            for i,x in enumerate(buf):
                valid=np.repeat(x[:,220:].astype(bool),[63,63,42,42,10],axis=1)
                dest[offsets[i]:offsets[i+1]]=standardize(x,valid,mean,std)
            del dest
            np.save(OUT/f'{name}_offsets.npy',offsets)
            buf.clear()
        print(part,'saved',flush=True)
    from preprocessing.train_aspects import export
    export(DATA/'features', OUT)
    config=dict(labels=labels,copies=copies,seed=seed,merge=MERGE,
                hashes={f.name:hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in sorted(OUT.glob('*')) if f.suffix in ('.npy','.npz','.json') and f.name!='config.json'})
    (OUT/'config.json').write_text(json.dumps(config,ensure_ascii=False))
    print(stats)
