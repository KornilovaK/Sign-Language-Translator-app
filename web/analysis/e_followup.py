"""Join completed E repeats to the original validation audit by video ID."""
import json,zipfile,sys
from pathlib import Path
from collections import Counter
import numpy as np
from analysis.e_common import OUT,D

def run(path):
    rows=json.loads((OUT/'validation.json').read_bytes())
    y=np.array([r['target'] for r in json.loads((D/'val.json').read_bytes())])
    bad=np.array([r['errors']==7 for r in rows])
    labels=json.loads((D/'config.json').read_bytes())['labels']
    z=zipfile.ZipFile(path)
    assert z.testzip() is None
    solved=np.zeros(len(y),int)
    for f in sorted(z.namelist()):
        if not f.endswith('/summary.json'): continue
        for key,v in json.loads(z.read(f)).items():
            prefix=f.removesuffix('summary.json')+v['path']+'/'
            cfg=json.loads(z.read(prefix+'settings.json'))
            history=list(map(json.loads,z.read(prefix+'history.jsonl').splitlines()))
            pred=json.loads(z.read(prefix+'best_val.json'))['predictions']
            assert len(history)==v['epochs_run'] and cfg['model']==key and not cfg['smoke']
            assert all(p['video_id']==r['id'] and p['target']==t for p,r,t in zip(pred,rows,y,strict=True))
            p=np.array([r['prediction'] for r in pred])
            solved+=p==y
            for r,label in zip(rows,p):r.setdefault('repeat',{})[f.split('/')[1]+'_'+key]=labels[label]
            print(prefix,v['best_epoch'],len(history),v['best_val']['macro_f1'],(bad&(p==y)).sum(),sum((p==y)&[r['predictions'][2]!=r['label'] for r in rows]),sum((p!=y)&[r['predictions'][2]==r['label'] for r in rows]))
    print(Counter(solved[bad]))
    for name,mask in [('all',bad),('persistent',bad&(solved==0)),('other',~bad)]:
        group=[r for r,t in zip(rows,mask) if t]
        print(name,len(group),[(k,sum(r[k]>=n for r in group)) for k,n in [('related',4),('votes',5),('internal',4),('absent',.5),('h',1),('swap',1),('top5',1)]])
    for s in ('a2d3f722','fc6e5caa','f2dc6eab'):
        ix=np.array([r['signer']==s for r in rows])
        support=np.bincount(y[~ix],minlength=len(labels))
        peers=np.bincount(y[~ix],weights=bad[~ix],minlength=len(labels))
        m=ix&(support[y]>0)
        print(s,m.sum(),bad[m].mean(),(peers[y[m]]/support[y[m]]).mean(),(ix&bad&(solved==0)).sum())
    errors=[dict(r,recovered=int(n)) for r,n,t in zip(rows,solved,bad) if t]
    (OUT/'followup.json').write_text(json.dumps(errors,indent=2,ensure_ascii=False))

if __name__=='__main__':run(sys.argv[1])
