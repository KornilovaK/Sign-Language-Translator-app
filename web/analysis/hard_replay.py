"""Compare re-detections on the same clips with frozen long E2. No training."""
import os,sys,io,zipfile,json,hashlib
os.environ.update(SLOVO_D='D6',SLOVO_SPLIT='v2')
from analysis.hard160 import D,CACHE,cases,methods,val,flags,offset,align
import numpy as np
import torch
from training.variants import build_model
from training.series_d import render
from preprocessing.full_slovo_features import build_features,standardize

def candidates(key):
    with np.load(CACHE/(key+'.pose.npz')) as z:
        pose,valid=z['pose'],z['valid'].astype(bool)
    with np.load(CACHE/(key+'.det.npz')) as z:
        xy,w,seen,ratio=z['xy'],z['world'],z['seen'],float(z['aspect'])
    scale=np.array([ratio,1.])
    span=np.linalg.norm((pose[:,11,:2]-pose[:,12,:2])*scale,axis=-1)
    valid &= span>.05
    span=np.where(valid,span,1.)
    ts=np.arange(len(span))[:,None]
    ok=np.zeros_like(seen)
    for k in range(4):
        order,_,ok[k]=align(xy[k],seen[k],pose,valid,scale,span)
        xy[k]=xy[k,ts,order]
        w[k]=w[k,ts,order]
    # Require agreement of 2 views and temporal support; neither is independent ground truth.
    delta=np.linalg.norm((xy[:,None,...,:2]-xy[None,...,:2])*scale,axis=-1).mean(-1)
    agree=((delta<.10*span[None,None,:,None])&ok[None]).sum(1)*ok
    winner=agree.argmax(0)
    hand=np.arange(2)[None,:]
    q=xy[winner,ts,hand]
    good=agree.max(0)>=2
    near=np.linalg.norm(np.diff(q[:,:,0,:2],axis=0)*scale,axis=-1)<.5*span[1:,None]
    near &=good[1:]&good[:-1]
    good &= np.vstack([near,[[False,False]]])|np.vstack([[[False,False]],near])
    if np.any(good.all(1)):
        good[good.all(1)&(np.linalg.norm((q[:,0,0,:2]-q[:,1,0,:2])*scale,axis=-1)<.09*span)]=False
    return pose,valid,ratio,seen,[(xy[i],w[i],ok[i]) for i in range(4)]+[(q,w[winner,ts,hand],good)]

@torch.inference_mode()
def run(path):
    torch.set_num_threads(1)
    z=zipfile.ZipFile(path)
    base='E_followup/long_20261220_80/'
    completed=json.loads(z.read(base+'summary.json'))['E2']
    state=torch.load(io.BytesIO(z.read(base+completed['path']+'/best.pt')),weights_only=True,map_location='cpu')
    assert state['digest']==hashlib.sha256((D/'config.json').read_bytes()+b'D6').hexdigest()
    expected=json.loads(z.read(base+completed['path']+'/best_val.json'))['predictions']
    labels=state['labels']
    net=build_model('E2',len(labels),True,relations=True)
    net.load_state_dict(state['model'])
    net.eval()
    s=np.load(D/'stats.npz')
    mean,std=s['mean'],s['std']
    fused,world=[np.load(D/f'val_{k}.npy',mmap_mode='r') for k in ['fused','world']]
    results=[]
    for r in cases:
        key=r['id']
        if not (CACHE/(key+'.det.npz')).exists():continue
        j=next(i for i,v in enumerate(val) if v['video_id']==key)
        sl=slice(*offset[j:j+2])
        x=render('D6',None,fused[sl],world[sl],flags[sl],mean,std)
        empty=~x[:,220:222].astype(bool).any(1)
        inp=[x]
        pose,valid,ratio,seen,options=candidates(key)
        counts=[]
        for xy,w,ok in options:
            assert not ok[~empty].any()
            raw,mask=build_features(xy,pose,np.column_stack((ok,valid)),ratio,1.)
            h=standardize(raw,mask,mean,std)
            a=x.copy()
            for l,b in [(0,210),(220,224)]:
                a[empty,l:b]=h[empty,l:b]
            a[empty,225:351]=(w*ok[...,None,None]*20).reshape(len(a),126)[empty]
            a[empty,351:353]=ok[empty]
            assert np.array_equal(a[~empty],x[~empty])
            inp.append(a)
            counts.append(int(ok.any(1).sum()))
        logits=net(torch.tensor(np.stack(inp)),torch.full((len(inp),),len(x))).numpy()
        target=val[j]['target']
        assert labels[target]==r['label']
        ranks=(logits>logits[:,target,None]).sum(1)+1
        assert expected[j]['video_id']==key and expected[j]['target']==target
        assert np.isfinite(logits).all()
        results.append(dict(archive_match=bool(logits[0].argmax()==expected[j]['prediction']),id=key,label=r['label'],empty=int(empty.sum()),raw=seen.any(2).sum(1).tolist(),
                accepted=counts,ranks=ranks.tolist(),top=[labels[i] for i in logits.argmax(1)]))
    print('n',len(results))
    if not results:return
    print('raw',np.sum([r['raw'] for r in results],0))
    print('accepted',np.sum([r['accepted'] for r in results],0))
    ranks=np.array([r['ranks'] for r in results])
    print('improved, worse, top1, top5, median', (ranks<ranks[:,0:1]).sum(0),(ranks>ranks[:,0:1]).sum(0),(ranks==1).sum(0),(ranks<=5).sum(0),np.median(ranks,0))
    if len(results)==160:
        (CACHE/'replay.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
if __name__=='__main__':run(sys.argv[1])
