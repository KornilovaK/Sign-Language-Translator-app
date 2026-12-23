"""Per-ID reference pool and local visual pairs, without test labels."""
from analysis.hard160 import CACHE,OUT,D,cases,train,val,peers,decode
import cv2,json,zipfile
import numpy as np
from pathlib import Path

def tracks(part,rows,wanted):
    offsets=np.load(D/f'{part}_offsets.npy')
    data=np.load(D/f'{part}_fused.npy',mmap_mode='r')
    stats=np.load(D/'stats.npz')
    mean,std=stats['mean'],stats['std']
    result={}
    for i,r in enumerate(rows):
        key=r['video_id']
        if key not in wanted:continue
        x=data[offsets[i]:offsets[i+1]]
        hands=x[:,220:222].astype(bool)
        valid=x[:,222:224].astype(bool)
        pts=(x[:,126:210]*std[126:210]+mean[126:210]).reshape(-1,2,21,2)
        # Select more frequently visible hand. No reflection or semantic hand assignment.
        side=valid.sum(0).argmax()
        q=pts[valid[:,side],side]
        seq=None
        if len(q)>=5:
            w=q[:,0]
            palm=np.linalg.norm(q[:,9]-w,axis=1)
            shape=np.linalg.norm(q[:,[4,8,12,16,20]]-w[:,None],axis=-1)/np.maximum(.04,palm[:,None])
            seq=np.column_stack([w,shape.clip(0,4)])[np.linspace(0,len(w)-1,16).round().astype(int)]
        result[key]=(np.array([1-hands.any(1).mean(),hands.all(1).mean(),len(x)]),seq)
    return result

def dist(a,b):
    # Time-normalized wrist positions and 2D finger extensions, in separate units.
    return np.array([np.linalg.norm(a[:,:2]-b[:,:2],axis=1).mean(),np.abs(a[:,2:]-b[:,2:]).mean()])

def run():
    pools=peers()
    other={r['video_id'] for pool in pools.values() for r in pool}
    t=tracks('train',train,other)|tracks('val',val,set(pools))
    result=[]
    for r in cases:
        key=r['id']
        a,x=t[key]
        p=pools[key]
        b=np.stack([t[v['video_id']][0] for v in p])
        m=np.median(b,axis=0)
        representative=min(p,key=lambda v:np.abs((t[v['video_id']][0]-m)/[1,1,50]).sum())
        seq=[t[v['video_id']][1] for v in p if t[v['video_id']][1] is not None]
        comp={}
        if x is not None and len(seq)>=2:
            between=np.median([dist(u,v) for i,u in enumerate(seq) for v in seq[:i]],axis=0)
            case=np.median([dist(x,v) for v in seq],axis=0)
            comp=dict(distance=case.tolist(),between=between.tolist())
        result.append(dict(id=key,label=r['label'],signer=r['signer'],sample=a.tolist(),median=m.tolist(),
                       reference=representative['video_id'],ref_signer=representative['signer'][:8],
                       peers=[v['video_id'] for v in p],**comp))
    (CACHE/'peers.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    archive=zipfile.ZipFile(D.parent.parent/'slovo-hd/slovo.zip')
    paths={Path(n).stem:n for n in archive.namelist() if n.endswith('.mp4')}
    cv2.setNumThreads(1)
    for r in result:
        dest=CACHE/(r['reference']+'.jpg')
        if not dest.exists():
            frames=[cv2.resize(im,(round(144*im.shape[1]/im.shape[0]),144),interpolation=cv2.INTER_AREA)
                    for _,im in decode(archive,paths,r['reference'],None)]
            assert cv2.imwrite(str(dest),np.hstack(frames))
if __name__=='__main__':run()
