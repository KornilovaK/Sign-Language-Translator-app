"""Build sparse fold-held-out MLP repairs. No changes to D arrays."""
import hashlib
import json
import numpy as np
import torch
from analysis.learn_xyz import DATA,OUT,interval,fuse,CACHE,ROOT
from analysis.component_risk import confidence,PARTS
from analysis.selective_xyz import net
from preprocessing.world_fill import gaps

D = DATA/'series-d'
F = DATA/'series-f'


def build(series='F'):
    dest = DATA/'series-h' if series=='H' else F
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with np.load(CACHE) as z,np.load(ROOT/'oof.npz') as o:
        mapping = dict(zip(z['signer'],o['folds']))
        assert all(mapping[s]==i for s,i in zip(z['signer'],o['folds']))
    lookup,records,expected = {},[],{}
    for part in (('train','val') if series=='H' else ('train','val','test')):
        flags = np.load(D/f'{part}_flags.npy',mmap_mode='r')
        off = np.load(D/f'{part}_offsets.npy')
        expected[part] = np.argwhere(flags[:,:2]==2)
        for i,r in enumerate(json.loads((D/f'{part}.json').read_bytes())):
            if part!='train':
                assert r['signer'] not in mapping
            if (flags[off[i]:off[i+1],:2]==2).any():
                lookup[r['video_id']] = part,off[i],mapping.get(r['signer'],0)
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            subset = [(i,u) for i,u in enumerate(z['video_id'].tolist()) if u in lookup]
            if not subset:
                continue
            off,p,m,w,h,x,y = [z[k] for k in ('offsets','pose','masks','width','height','h0','h1')]
        for i,uid in subset:
            part,start,fold = lookup.pop(uid)
            sl = slice(*off[i:i+2])
            pose,mask,aspect = p[sl],m[sl].astype(bool),w[i]/h[i]
            with np.load(OUT/'clips'/f'{uid}.npz') as z:
                a = fuse(np.stack((x[sl],y[sl]),1),mask[:,:2],z['image_xyz'],z['world_xyz'],
                         z['present'],pose,mask[:,2],aspect)
            for l,b,s in gaps(a):
                feat,base,_ = interval(a,a,l,s,b-l,aspect,pose)
                records.append((part,start+l,s,b-l,fold,feat,base))
    assert not lookup
    parts,starts,sides,n,folds,x,base = map(np.asarray,zip(*records))
    pred = np.full_like(base,np.nan)
    conf = np.zeros((len(x),9),'f')
    for i in np.unique(folds):
        ix = folds==i
        if series=='H':
            from analysis.kinematic import Inference,gate_features
            model = Inference(i)
            p = model(1,x[ix],base[ix])
            q = model(4,x[ix],base[ix])
            risk = model.risks[0].predict_proba(gate_features(x[ix],p,q),thread_count=1)[:,1]
            pred[ix] = p*.02
            conf[ix] = (1-risk)[:,None]
            continue
        with np.load(ROOT/f'fold{i}.npz') as z:
            inp = np.clip((x[ix]-z['mean'])/z['std'],-6,6)*(np.arange(3)<n[ix,None])[...,None]
        model = net('mlp')
        model.load_state_dict(torch.load(ROOT/f'mlp{i}.pt',map_location='cpu',weights_only=True))
        with torch.no_grad():
            r = model.eval()(torch.from_numpy(inp).transpose(1,2)).transpose(1,2).numpy()
        pred[ix] = (base[ix]+r.reshape(base[ix].shape))*.02
    if series=='F':
        conf = confidence(x,None,None,n,folds,'base').astype('f')
    assert np.isfinite(pred).all() and ((conf>=0)&(conf<=1)).all()
    cfg = dict(parts=PARTS,version='F1',hashes={},counts={})
    if series=='H':
        cfg.update(version='H1',parts=['interval confidence broadcast to nine channels'],
                   store=hashlib.sha256((D/'config.json').read_bytes()).hexdigest())
    for part,locations in expected.items():
        rows = sorted((starts[i]+j,sides[i],pred[i,j],conf[i]) for i in np.flatnonzero(parts==part)
                      for j in range(n[i]))
        frames,slots,xyz,c = map(np.asarray,zip(*rows))
        assert np.array_equal(np.column_stack((frames,slots)),locations)
        path = dest/f'{part}.npz'
        np.savez(path,frames=frames,slots=slots,xyz=xyz,confidence=c)
        cfg['hashes'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        cfg['counts'][part] = dict(intervals=int((parts==part).sum()),hand_frames=len(rows),
                                    clips=len(np.unique(np.searchsorted(np.load(D/f'{part}_offsets.npy'),frames,'right'))))
        print(part,cfg['counts'][part],flush=True)
    (dest/'config.json').write_text(json.dumps(cfg,indent=2))


if __name__=='__main__':
    build()
