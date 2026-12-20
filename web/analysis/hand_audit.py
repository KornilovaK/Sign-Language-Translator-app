"""Independent wrist-location check against the two Pose chains on original train v2."""
from collections import Counter,defaultdict
import json
import numpy as np
from preprocessing.slovo_data import DATA
from analysis.variation_robustness import DEST

def main():
    rows={r['video_id']:r for r in json.loads((DATA/'balanced-v2/prepared/train.json').read_bytes()) if r['label']!='no_event'}
    candidates=json.loads((DEST/'screened.json').read_bytes())
    chosen={uid for r in candidates if r['hands']==1 for uid in r['clips']}
    out={}
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as f:
            h=np.stack([f['h0'][:,0,:2],f['h1'][:,0,:2]],1)
            pose=f['pose'][:,:,:2]
            m=f['masks'].astype(bool)
            for uid,a,b,w,height in zip(f['video_id'].tolist(),f['offsets'],f['offsets'][1:],f['width'],f['height']):
                if uid not in rows:continue
                scale=np.array([w/height,1])
                p=pose[a:b]*scale
                wrists=h[a:b]*scale
                span=np.linalg.norm(p[:,11]-p[:,12],axis=-1)
                v=m[a:b,:2]&m[a:b,2,None]&(span[:,None]>=.05)
                j=int(v.sum(0).argmax())
                if v[:,j].mean()<.85 or v[:,1-j].mean()>.1:continue
                d=np.linalg.norm(p[:,15:17]-wrists[:,j,None],axis=-1)/span[:,None].clip(.05)
                nearest=d.argmin(1)
                idx=np.arange(b-a)
                arm=np.linalg.norm(p[:,13:15]-p[:,15:17],axis=-1)/span[:,None].clip(.05)
                ok=v[:,j]&(d.min(1)<.22)&(abs(d[:,0]-d[:,1])>.15)&(arm[idx,nearest]>.07)&(arm[idx,nearest]<1.5)
                votes=np.bincount(nearest[ok],minlength=2)
                side=int(votes.argmax()) if votes.sum()>=max(8,.5*(b-a)) and votes.max()>=.9*votes.sum() else None
                screen=(wrists[:,j,0]-(p[:,11,0]+p[:,12,0])/2)[v[:,j]]
                out[uid]=dict(label=rows[uid]['label'],signer=rows[uid]['signer'],slot=j,pose=side,
                 votes=votes.tolist(),frames=int(b-a),screen=float(np.median(screen)),shortlisted=uid in chosen)
    assert chosen<=out.keys()
    for group in [out.values(),[out[u] for u in chosen]]:
        print(len(group),Counter((r['slot'],r['pose']) for r in group))
        print('screen',Counter((r['slot'],r['screen']>0) for r in group))
        by=defaultdict(list)
        for r in group:by[r['signer'],r['label']].append(r)
        diff=[g for g in by.values() if len(set(r['slot'] for r in g))==2]
        print('mixed ID-label',len(diff),'both pose',sum({0,1}<=set(r['pose'] for r in g) for g in diff))
    print('examples')
    for u,r in out.items():
        if r['shortlisted'] and r['label'] in ('наш','когда'):
            print(r['label'],u[:6],r['signer'][:6],r['slot'],r['pose'],r['votes'])
    (DEST/'hand-audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':main()
