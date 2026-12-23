"""Audit joint errors on validation. Local Slovo sources only."""
from pathlib import Path
import json, sys, zipfile, tempfile
from collections import Counter
import numpy as np
from training.logos import mapping
from preprocessing.slovo_data import DATA

D=DATA/'series-d'
OUT=DATA/'common-e'
OUT.mkdir(exist_ok=True)

def videos(ids,selected):
    import cv2
    cv2.setNumThreads(1)
    source=zipfile.ZipFile(DATA.parent/'slovo-hd/slovo.zip')
    paths={Path(n).stem:n for n in source.namelist() if n.endswith('.mp4')}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'clip.mp4'
        for i in np.argsort(~selected,kind="stable"):
            key=ids[i]
            cache=OUT/(key+'.json')
            if cache.exists() and (not selected[i] or cache.with_suffix('.jpg').exists()):
                continue
            path.write_bytes(source.read(paths[key]))
            cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            take=set(np.linspace(0,n-1,7).round().astype(int))
            frames=[]
            for j in range(n):
                if not cap.grab(): break
                if j in take:
                    ok,b=cap.retrieve()
                    if ok:
                        h,w=b.shape[:2]
                        frames.append(cv2.resize(b,(round(w*144/h),144),interpolation=cv2.INTER_AREA))
            cap.release()
            if not frames: raise ValueError(key)
            gray=np.array([cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in frames])
            if selected[i]: cv2.imwrite(str(cache.with_suffix('.jpg')),np.hstack(frames))
            cache.write_text(json.dumps(dict(light=float(gray.mean()),contrast=float(gray.std()),
                sharp=float(np.median([cv2.Laplacian(f,cv2.CV_64F).var() for f in gray])),height=h,width=w)))
            if i%100==0: print(i,flush=True)

def run(path):
    rows=json.loads((D/'val.json').read_bytes())
    labels=json.loads((D/'config.json').read_bytes())['labels']
    g=np.array(mapping(labels))
    ids=[r['video_id'] for r in rows]
    y=np.array([r['target'] for r in rows])
    z=zipfile.ZipFile(path)
    summary=json.loads(z.read('E/summary.json'))
    assert sorted(summary)==[f'E{i}' for i in range(7)]
    preds=[]
    for name in sorted(summary):
        v=json.loads(z.read('E/'+summary[name]['path']+'/best_val.json'))['predictions']
        assert [r['video_id'] for r in v]==ids and np.array_equal(y,[r['target'] for r in v])
        preds.append(v)
    p=np.array([[r['prediction'] for r in v] for v in preds]).T
    missed=(p!=y[:,None]).all(1)
    assert missed.sum()==486
    if '--video' in sys.argv: videos(ids,missed)
    logits=np.load(DATA/'E_logits.npz')
    assert ids==logits['ids'].tolist()
    x=logits['logits'].mean(0)
    rank=1+(x>x[np.arange(len(y)),y,None]).sum(1)
    off=np.load(D/'val_offsets.npy')
    flags=np.load(D/'val_flags.npy')
    repair=np.load(DATA/'series-h/val.npz')
    clips=np.searchsorted(off,repair['frames'],'right')-1
    report=[]
    for i,r in enumerate(rows):
        f=flags[off[i]:off[i+1]]
        obs=(f[:,:2]>0)
        active=obs.any(1)
        gaps=~active & np.maximum.accumulate(active) & np.maximum.accumulate(active[::-1])[::-1]
        vote,n=Counter(p[i].tolist()).most_common(1)[0]
        cache=OUT/(ids[i]+'.json')
        report.append(dict(id=ids[i],signer=r['signer'][:8],label=labels[y[i]],errors=int((p[i]!=y[i]).sum()),
            predictions=[labels[t] for t in p[i]],votes=n,mode=labels[vote],rank=int(rank[i]),
            top5=sum(int(v[i]['top5']) for v in preds),mapped=bool(g[y[i]]>=0),
            related=int(((g[y[i]]>=0)&(g[y[i]]==g[p[i]])&(y[i]!=p[i])).sum()),
            frames=len(f),absent=float((~active).mean()),internal=int(gaps.sum()),
            both=float(obs.all(1).mean()),swap=int(f[:,4].sum()),old=int((f[:,:2]==2).sum()),
            h=int((clips==i).sum()),hard=int((repair['confidence'][clips==i,0]>=.90).sum()),
            **(json.loads(cache.read_bytes()) if cache.exists() else {})))
    (OUT/'validation.json').write_text(json.dumps(report,ensure_ascii=False))
    (OUT/'errors.json').write_text(json.dumps([r for r in report if r['errors']==7],ensure_ascii=False,indent=2))

if __name__=='__main__': run(sys.argv[1])
