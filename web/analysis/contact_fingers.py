"""Sensitivity check including thumb, index and pinky estimates from Pose."""
import json
import numpy as np
from analysis.contact_audit import masks,OUT,DATA,stretches
from collections import Counter


def run():
    meta={r['uid']:r for r in json.loads((OUT/'audit.json').read_bytes())}
    rows=[]
    for path in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(path) as z:
            ids,off,p,m,w,h=[z[k] for k in ('video_id','offsets','pose','masks','width','height')]
        for i,u in enumerate(ids.tolist()):
            a=w[i]/h[i]
            sl=slice(*off[i:i+2])
            pose=p[sl]
            valid,d,c,prev=masks(pose,m[sl].astype(bool),a)
            xy=pose[:,:,:2]*[a,1.]
            width=np.linalg.norm(xy[:,11]-xy[:,12],axis=1).clip(.05)
            distances=np.linalg.norm(xy[:,15:23:2,None]-xy[:,None,16:23:2],axis=-1)
            dist=distances.min((1,2))/width
            near=valid&(dist<.12)
            far=valid&(dist>=.4)
            r=dict(uid=u,label=meta[u]['label'])
            for k,b in [('near',near),('far',far)]:
                r[k]=[int(x.sum()) for x in (b,b&(c<2),b&prev,b&prev&(c<2))]
            r['gap']=any(j-i>=3 for i,j in stretches(near&(c<2)))
            rows.append(r)
    (OUT/'fingers.json').write_text(json.dumps(rows,ensure_ascii=False))
    rows=[r for r in rows if r['label']!='no_event']
    for k in ('near','far'):
        x=np.sum([r[k] for r in rows],axis=0)
        print(k,x,x[3]/x[2])
    print('gaps',sum(r['gap'] for r in rows),Counter(r['label'] for r in rows if r['gap']).most_common(10))
    for name in ['дом','спать','мир','знать','да']:
        print(name,np.sum([r['near'] for r in rows if r['label']==name],axis=0))
    diffs=[r['near'][3]/r['near'][2]-r['far'][3]/r['far'][2] for r in rows if r['near'][2] and r['far'][2]]
    print('paired clips, mean and 95% clip bootstrap',len(diffs),np.mean(diffs),
          np.percentile(np.random.default_rng(283).choice(diffs,(3000,len(diffs))).mean(1),[2.5,97.5]))
    print('clips with proximity',sum(bool(r['near'][0]) for r in rows))


if __name__=='__main__':
    run()
