"""Balanced, train-only recovery audit. One random eligible gap per clip."""
import argparse
import json
import tempfile
import zipfile
from pathlib import Path
import cv2
import numpy as np
from analysis.recovery_strata import R,V,ROOT,ci


def measure(archive,path,start,n):
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp)/'video.mp4'
        f.write_bytes(archive.read(path))
        cap = cv2.VideoCapture(str(f),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        try:
            for _ in range(start):
                assert cap.grab()
            frames = []
            for _ in range(n):
                ok,img = cap.read()
                if not ok:
                    raise ValueError(path)
                h,w = img.shape[:2]
                k = min(1.,640/max(h,w))
                gray = cv2.cvtColor(cv2.resize(img,None,fx=k,fy=k),cv2.COLOR_BGR2GRAY)
                frames.append([gray.mean(),gray.std(),cv2.Laplacian(gray,cv2.CV_32F).var()])
            return np.mean(frames,axis=0)
        finally:
            cap.release()


def build(tag):
    d = dict(np.load(V/f'{tag}.npz'))
    p = dict(np.load(R/f'{tag}.npz'))
    s,u,n = d['signer'],d['uid'],d['length']
    np.testing.assert_allclose(np.linalg.norm(d['base']-d['target'],axis=-1).mean(-1),p['err_adaptive'],atol=.001)
    rng = np.random.default_rng(904)
    pool = []
    for signer in np.unique(s):
        clips = np.unique(u[s==signer])
        if len(clips)>=40:
            pool.append([rng.choice(np.flatnonzero(u==uid)) for uid in rng.permutation(clips)])
    count = min(map(len,pool))
    ix = np.array([row[:count] for row in pool]).ravel()
    assert len(np.unique(u[ix]))==len(ix)
    out = {k:d[k][ix] for k in ('uid','signer','start','length','side','mode')}
    for name in ['adaptive','blend','mlp']:
        out[name] = p['err_'+name][ix].sum(1)/n[ix]
    out['bad'] = (p['err_blend'][ix].max(1)>10)*100.
    out['speed'] = d['features'][ix,0,3]
    out['span'] = d['features'][ix,0,5]
    out['shape'] = d['features'][ix,0,6]
    cache = V/'capture'
    cache.mkdir(exist_ok=True)
    measurements = []
    cv2.setNumThreads(1)
    with zipfile.ZipFile(ROOT.parent.parent/'slovo-hd/slovo.zip') as archive:
        paths = {Path(k).stem:k for k in archive.namelist() if k.endswith('.mp4')}
        for j,i in enumerate(ix):
            uid = u[i]
            file = cache/f"{uid}-{d['start'][i]}-{n[i]}.npy"
            if not file.exists():
                np.save(file,measure(archive,paths[uid],d['start'][i],n[i]))
            with np.load(ROOT/'clips'/f'{uid}.npz') as z:
                measurements.append([*np.load(file),float(z['source_fps']),int(z['width']),int(z['height'])])
            if j%50==0:
                print(j,len(ix),flush=True)
    out.update(zip(['light','contrast','sharpness','fps','width','height'],np.array(measurements).T))
    out['speed'] *= out['fps']
    np.savez(R/f'{tag}_balanced.npz',**out)
    return out


def summarize(d,tag):
    s = d['signer']
    ids = np.unique(s)
    m = len(s)
    assert len(set(d['uid']))==m and len(set(np.unique(s,return_counts=True)[1]))==1
    y = np.column_stack([d['blend'],d['adaptive'],d['blend']-d['adaptive'],
                         d['blend']-d['mlp'],d['bad']])
    r = dict(n=m,ids=[str(t) for t in ids],columns=['blend','adaptive','delta','vs_mlp','bad_pct'],
             overall=ci(s,y),factors={})
    # Within-ID thirds keep signer weights equal even with different cameras.
    fields = ['speed','light','contrast','sharpness','span','shape']
    for key in fields:
        x = d[key]
        assert np.isfinite(x).all()
        bins = np.empty(m,int)
        for t in ids:
            ix = np.flatnonzero(s==t)
            for j,g in enumerate(np.array_split(ix[np.argsort(x[ix])],3)):
                bins[g] = j
        diff = np.array([y[(s==t)&(bins==2)].mean(0)-y[(s==t)&(bins==0)].mean(0) for t in ids])
        r['factors'][key] = dict(medians=[float(np.median(x[bins==j])) for j in range(3)],
            thirds=[ci(s[bins==j],y[bins==j]) for j in range(3)],
            high_low=ci(ids,diff),by_id=diff[:,0].tolist())
    def fit(mask):
        # Fixed effects for identity, damage and gap duration. Shape uses world anchors.
        def indicators(k):
            x = d[k][mask]
            return (x[:,None]==np.unique(x)[1:]).astype(float)
        a = np.column_stack([np.ones(mask.sum()),indicators('signer'),indicators('mode'),indicators('length')])
        z = np.column_stack([np.log1p(d[k]) if k in ('speed','sharpness','shape') else d[k] for k in fields])
        z = (z-z.mean(0))/z.std(0)
        design = np.column_stack([a,z[mask]])
        coef,_,rank,_ = np.linalg.lstsq(design,y[mask,0],rcond=None)
        assert rank==design.shape[1]
        return coef[-len(fields):]
    leave = np.array([fit(s!=t) for t in ids])
    r['adjusted_mm_per_sd'] = dict(zip(fields,np.column_stack([fit(np.ones(m,dtype=bool)),leave.min(0),leave.max(0)]).tolist()))
    r['capture'] = {k:np.unique(d[k]).tolist() for k in ['width','height','fps']}
    (R/f'{tag}_conditions.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    return r


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    tag = 'partial' if parser.parse_args().partial else 'expanded'
    print(summarize(build(tag),tag)['overall'])
