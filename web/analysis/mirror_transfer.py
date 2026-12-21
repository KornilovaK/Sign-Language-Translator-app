"""Leave-one-out matching to hand-reviewed text anchors, without automatic flips."""
from collections import defaultdict,Counter
import json,cv2
import numpy as np
from analysis.mirror_scan import ROOT
from analysis.mirror_scenes import align,features,load

def run():
    cv2.setNumThreads(1)
    scenes={}
    for f in ROOT.glob('scenes_?.json'):scenes.update(json.loads(f.read_bytes()))
    labels=json.loads((ROOT/'anchors.json').read_bytes())
    by_user=defaultdict(list)
    for u in labels:by_user[scenes[u][0]].append(u)
    votes={};audit=[]
    for user,ids in by_user.items():
        anchors=[load(u) for u in ids]
        templates=np.stack([features(x) for x in anchors])
        for u,(person,group,_) in scenes.items():
            if user!=person:continue
            im=load(u)
            d=np.stack([np.sqrt(np.mean((templates-features(x))**2,axis=1)) for x in [im,im[:,::-1]]])
            evidence=[]
            for k in np.argsort(d.min(0))[:5]:
                if ids[k]==u or d[:,k].min()>.20:continue
                a,b=[align(x,anchors[k]) for x in (im,im[:,::-1])]
                if max(a,b)<14 or max(a,b)<3*min(a,b)+8:continue
                if d[int(b>a),k]>.20:continue
                mirrored=(labels[ids[k]]=='reflected') ^ (b>a)
                evidence.append([ids[k],a,b,'reflected' if mirrored else 'direct'])
            if evidence:
                unique=set(e[-1] for e in evidence)
                orientation=evidence[0][-1] if len(unique)==1 and len(evidence)>=2 else 'unknown'
                votes[u]={'proposal':orientation,'evidence':evidence}
                if u in labels:audit.append([u,labels[u],orientation])
    (ROOT/'transfer.json').write_text(json.dumps(votes))
    print('candidates excluding anchors',Counter(v['proposal'] for u,v in votes.items() if u not in labels))
    print('held out',len(labels),Counter((a,b) for u,a,b in audit))
if __name__=='__main__':run()
