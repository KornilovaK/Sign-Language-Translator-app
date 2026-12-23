"""Per-clip paired statistics. Conditional on the selected cases and reference pool."""
from analysis.hard160 import CACHE,OUT
import numpy as np
import json

def main():
    peers=json.loads((CACHE/'peers.json').read_bytes())
    val=json.loads((OUT/'validation.json').read_bytes())
    results={}
    for source in ('train','val','exclude_a2'):
        pairs=[]
        for item in peers:
            if item['label']=='no_event' or (source=='exclude_a2' and item['signer']=='a2d3f722'):continue
            target=item['sample'][:2]
            ref=item['median'][:2]
            if source=='val':
                ids={}
                for row in val:
                    if row['label']==item['label'] and row['signer']!=item['signer']:
                        ids.setdefault(row['signer'],[]).append([row['absent'],row['both']])
                if not ids:continue
                ref=np.median([np.median(items,0) for items in ids.values()],0)
            pairs.append((item['signer'],target,ref))
        people,g=np.unique([p[0] for p in pairs],return_inverse=True)
        a,b=[np.array([p[i] for p in pairs]) for i in (1,2)]
        rng=np.random.default_rng(481)
        w=rng.exponential(size=(5000,len(people)))[:,g]
        ci=np.percentile(100*(w@(a-b))/w.sum(1)[:,None],[2.5,97.5],axis=0)
        results[source]=dict(n=len(a),people=len(people),sample=a.mean(0).tolist(),reference=b.mean(0).tolist(),
           difference_pp=(100*(a-b).mean(0)).tolist(),ci_pp=ci.tolist())
    movement=[t for t in peers if t['label']!='no_event' and 'distance' in t]
    x,y=[np.array([r[k] for r in movement]) for k in ('distance','between')]
    results['motion']=dict(n=len(x),median_case=np.median(x,0).tolist(),median_peer=np.median(y,0).tolist(),higher=(x>y).sum(0).tolist())
    print(results)
    (CACHE/'stats.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
