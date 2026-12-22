"""Supplement the frozen image-XY gate on unsupported interior gaps only."""
from collections import Counter, defaultdict
import json
import numpy as np
from catboost import CatBoostClassifier
from analysis.sequence_data import ROOT
from analysis.natural_gaps import RESULT, DATA, prepare, stretches

def norm(x):
    return np.linalg.norm(x, axis=-1)


def interpolate(a, b, pose):
    """Batch of endpoint pairs [B,21,2], Pose wrists [B,n+2,2,2], target first."""
    n = pose.shape[1]-2
    t = np.arange(1,n+1)[None,:,None,None]/(n+1)
    pred = a[:,None]*(1-t)+b[:,None]*t
    wrists = pose[:,:,0]
    delta = norm(b-a)
    shape = norm((b-b[:,:1])-(a-a[:,:1]))
    offset = norm(wrists[:,[0,-1]]-np.stack([a[:,0],b[:,0]],1))
    speed = norm(np.diff(wrists,axis=1))
    miss = norm(pred[:,:,0]-wrists[:,1:-1])
    x = np.column_stack([np.full(len(a),n),delta.mean(1),delta.max(1),delta[:,0],
                         shape.mean(1),shape.max(1),offset.max(1),speed.max(1),
                         speed.mean(1),miss.mean(1),miss.max(1),
                         norm(wrists-pose[:,:,1]).min(1),
                         norm(a-a[:,:1]).max(1),norm(b-b[:,:1]).max(1)])
    return pred, x


def controls():
    with np.load(ROOT/'windows.npz') as z:
        h,w,f,s = (z[k] for k in ('hands','wrists','fold','signer'))
    groups = dict(zip(s.tolist(),f.tolist()))
    assert all(groups[k]==v for k,v in zip(s,f))
    rows = []
    for n in range(1,10):
        l = (11-n)//2
        for side in (0,1):
            pred,x = interpolate(h[:,l-1,side],h[:,l+n,side],w[:,l-1:l+n+1,::1-2*side])
            err = norm(pred-h[:,l:l+n,side]).mean(2).max(1)
            rows.append((x,err,f))
    return groups, *map(np.concatenate,zip(*rows))


def candidates(data,l,b):
    valid,_,h,w,seen,span = data
    if not l or b>=len(h) or b-l>9 or not valid[l-1:b+1].all():
        return []
    parts = []
    for side in (0,1):
        for start,end in stretches(~seen[l:b,side])+l:
            if not (seen[start-1,side] and seen[end,side]):
                return []
            scale = span[(start+end)//2]
            pose = w[start-1:end+1,::1-2*side]/scale
            a,c = h[[start-1,end],side]/scale
            # Reject ambiguous anchors and large discrepancies with Pose.
            d = norm(np.stack([a[0],c[0]])[:,None]-pose[[0,-1]])
            if not np.isfinite(d).all() or (d[:,0]>.25).any() or (d[:,0]+.04>=d[:,1]).any():
                return []
            pred,x = interpolate(a[None],c[None],pose[None])
            if not np.isfinite(x).all():
                return []
            parts.append((int(start),side,pred[0]*scale,x[0]))
    return parts


def collect(rows,groups):
    index = defaultdict(list)
    for i,r in enumerate(rows):
        if r['status']!='scored' and r['length']<=9:
            index[r['uid']].append(i)
    examples = []
    for file in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(file) as z:
            ids,off,p,m,w,h,x,y = [z[k] for k in ('video_id','offsets','pose','masks','width','height','h0','h1')]
        for j,u in enumerate(ids.tolist()):
            if u not in index:
                continue
            sl = slice(*off[j:j+2])
            data = prepare(np.stack([x[sl],y[sl]],1),p[sl],m[sl].astype(bool),w[j]/h[j])
            for i in index[u]:
                r = rows[i]
                l = r['start']
                for t,side,pts,feat in candidates(data,l,l+r['length']):
                    examples.append((i,t,side,pts,feat,groups.get(r['signer'],-1)))
    return examples


def run():
    groups,x,err,fold = controls()
    rows = json.loads((RESULT/'bounded.json').read_bytes())
    parts = collect(rows,groups)
    print('parts',len(parts),flush=True)
    real = np.stack([p[4] for p in parts])
    group = np.array([p[-1] for p in parts])
    score = np.full(len(err),np.nan)
    risk = np.full(len(parts),np.nan)
    for k in [*np.unique(fold),-1]:
        train = fold!=k
        model = CatBoostClassifier(iterations=90,depth=5,learning_rate=.12,random_seed=42,
                                   allow_writing_files=False,thread_count=2,verbose=False)
        model.fit(x[train],(err[train]>.05).astype(int))
        if k!=-1:
            score[~train] = model.predict_proba(x[~train])[:,1]
        else:
            model.save_model(str(RESULT/'single_hand.cbm'))
        if (group==k).any():
            risk[group==k] = model.predict_proba(real[group==k])[:,1]
    assert np.isfinite(score).all() and np.isfinite(risk).all()
    results = {}
    for n in range(10):
        mask = x[:,0]==n if n else np.ones(len(x),bool)
        accept = mask & (score<=.05)
        fails = accept & (err>.05)
        results[n] = [int(mask.sum()),int(accept.sum()),int(fails.sum())]
    print('synthetic total, accepted, failed',results,flush=True)
    (RESULT/'fallback_controls.json').write_text(json.dumps(results))
    extra = {}
    for (i,t,side,pts,_,_),v in zip(parts,risk):
        item = extra.setdefault(i,dict(**rows[i],parts=[],risk=0.))
        item['risk'] = min(1.,item['risk']+float(v))
        item['parts'].append(dict(t=t,side=side,xy=pts.tolist(),risk=float(v)))
    out = list(extra.values())
    (RESULT/'fallback.json').write_text(json.dumps(out,allow_nan=False))
    key = lambda r:(r['uid'],r.get('start'))
    pilot = {key(r) for r in json.loads((RESULT/'pilot.json').read_bytes())}
    for label,sub in [('all',out),('pilot',[r for r in out if key(r) in pilot])]:
        print(label,len(sub),Counter(r['status'] for r in sub if r['risk']<=.05),
              [sum(r['risk']<=t for r in sub) for t in (.05,.1,.2)])

if __name__=='__main__':
    run()
