import json
from collections import Counter
from analysis.contact_audit import OUT,masks
import numpy as np


def paired(rows):
    rng=np.random.default_rng(508)
    for k in ['near20','near30','near40']:
        pairs=[r for r in rows if r[k][3] and r['far'][3]]
        diff=np.array([r[k][4]/r[k][3]-r['far'][4]/r['far'][3] for r in pairs])
        print(k,'paired clips',len(diff),'difference pp and clip bootstrap',100*diff.mean(),
              np.percentile(rng.choice(diff,(2000,len(diff))).mean(1)*100,[2.5,97.5]))
    print('most gaps',Counter(r['label'] for r in rows if r['gaps']).most_common(12))


def compare():
    rows={r['uid']:r for r in json.loads((OUT/'audit.json').read_bytes())}
    paired([r for r in rows.values() if r['label']!='no_event'])
    sel=json.loads((OUT/'selection.json').read_bytes())
    stats=Counter()
    result=[]
    for uid,(group,i) in sel.items():
        with np.load(OUT/(uid+'.npz')) as z:
            m=z['m'].astype(bool)
            valid,d,c,_=masks(z['p'],m,z['aspect'])
            counts={'old':c,'full':np.isfinite(z['full'][:,:,0,0]).sum(1),
                    'crop':np.isfinite(z['crop'][:,:,0,0]).sum(1)}
            counts['either']=np.maximum(counts['full'],counts['crop'])
            row=dict(uid=uid,label=rows[uid]['label'],group=group,frame=i,
                     target={k:int(v[i]) for k,v in counts.items()},
                     two={k:int((v==2).sum()) for k,v in counts.items()},n=len(c))
            result.append(row)
            if group=='case':
                print(row['label'],row['two'],len(c))
                continue
            for k,v in counts.items():
                if k=='old': stats[group,'n']+=1
                stats[group,k]+=int(v[i]==2)
            near=valid&(d<.3)
            xy=z['p'][:,:,:2]*[z['aspect'],1.]
            width=np.linalg.norm(xy[:,11]-xy[:,12],axis=1).clip(.05)
            distances=np.linalg.norm(xy[:,15:23:2,None]-xy[:,None,16:23:2],axis=-1)
            fingers=valid&(distances.min((1,2))/width<.12)
            for tag,flag in [('drop',near&(c<2)),('kept',near&(c==2)),('finger_drop',fingers&(c<2)),
                             ('finger_kept',fingers&(c==2)),('all',np.ones_like(near))]:
                stats[tag,'n']+=int(flag.sum())
                for k,v in counts.items():
                    stats[tag,k]+=int((flag&(v==2)).sum())
    (OUT/'pilot.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    for g in ('loss','retained','far','drop','kept','finger_drop','finger_kept','all'):
        print(g,{k:stats[g,k] for k in ['n','old','full','crop','either']})


if __name__=='__main__':
    compare()
