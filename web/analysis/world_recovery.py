"""Lightweight interpolation of true MediaPipe per-hand xyz in metres."""
from functools import lru_cache
import json
import numpy as np
from analysis.sequence_eval import kalman_weights, PARENT
from analysis.contact_audit import DATA
from analysis.adaptive_report import bootstrap

OUT=DATA/'contact-study'/'world-recovery'
LENGTHS=(1,2,3,4,5,7,9)
METHODS=('linear','kalman','bone')


@lru_cache(None)
def weights(length,context=2):
    if length not in LENGTHS or context not in (1,2):
        raise ValueError('unsupported gap')
    t=np.arange(context,context+length)
    known=np.r_[0:context,context+length:2*context+length]
    return kalman_weights(known,t)


def recover(left,right,length,method='linear'):
    """Only past and future anchors are passed in, ordered chronologically."""
    a,b=np.asarray(left),np.asarray(right)
    if (length not in LENGTHS or method not in METHODS or a.ndim!=3 or b.ndim!=3
        or a.shape[1:]!=(21,3) or b.shape[1:]!=(21,3) or not len(a) or not len(b)):
        raise ValueError('need non-empty arrays of 21x3 landmarks on both sides')
    n=min(2,len(a),len(b))
    anchors=np.concatenate([a[-n:],b[:n]])
    if not np.isfinite(anchors).all():
        raise ValueError('invalid anchors')
    u=np.arange(1,length+1,dtype='f')[:,None,None]/(length+1)
    if method=='linear' or n==1:
        return a[-1]*(1-u)+b[0]*u
    x=(weights(length,n)@anchors.reshape(2*n,63)).reshape(length,21,3)
    if method=='bone':
        v=x[:,1:]-x[:,PARENT]
        lengths=np.linalg.norm(anchors[:,1:]-anchors[:,PARENT],axis=-1)
        ref=np.median(lengths,axis=0)
        v*=ref[None,:,None]/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-7)
        for j,parent in enumerate(PARENT):
            x[:,j+1]=x[:,parent]+v[:,j]
    return x


def errors(x,y):
    err=np.linalg.norm(x-y,axis=-1)*1000
    v=x[:,1:]-x[:,PARENT]
    ref=y[:,1:]-y[:,PARENT]
    return np.array([err.mean(),err.mean(1).max(),err[:,4::4].mean(),(err<=10).mean(),
        np.abs(np.linalg.norm(v,axis=-1)-np.linalg.norm(ref,axis=-1)).mean()*1000,
        np.linalg.norm((x-x[:,:1])-(y-y[:,:1]),axis=-1).mean()*1000])


def run():
    OUT.mkdir(exist_ok=True)
    tr={r['video_id']:r for r in json.loads((DATA/'balanced-v2/prepared/train.json').read_bytes()) if r['label']!='no_event'}
    rng=np.random.default_rng(20261221)
    rows=[];scores=[]; examples=[]; shifts=[]
    for path in sorted((DATA.parent/'slovo-extended/paired-features').glob('*.npz')):
        if path.stem not in tr:continue
        with np.load(path) as z:
            xyz=z['world_xyz'];present=z['present']
        if len(xyz)<13:continue
        for hand in (0,1):
            valid=present[:,hand]&np.isfinite(xyz[:,hand]).all((1,2))
            starts=np.flatnonzero(np.convolve(valid,np.ones(13),'valid')==13)
            if not len(starts):continue
            start=int(rng.choice(starts))
            a=xyz[start:start+13,hand]
            rows.append((path.stem,tr[path.stem]['signer'],hand,start))
            result=[]; motion=[]
            for length in LENGTHS:
                i=(13-length)//2
                left,right=a[i-2:i],a[i+length:i+length+2]
                truth=a[i:i+length]
                motion.append(float(np.linalg.norm(left[-1]-right[0],axis=1).mean()*1000))
                result.append([errors(recover(left,right,length,m),truth) for m in METHODS])
                if len(rows)==1:
                    examples.append(dict(length=length,anchors=np.concatenate([left,right]).reshape(4,63).tolist(),
                                         expected=recover(left,right,length).reshape(length,63).tolist()))
            scores.append(result); shifts.append(motion)
    scores=np.array(scores)
    ci=bootstrap(np.array([r[1] for r in rows]))
    report=dict(clips=len(set(r[0] for r in rows)),signers=len(set(r[1] for r in rows)),hands=len(rows),
                scenarios=len(rows)*len(LENGTHS),frames=len(rows)*sum(LENGTHS))
    for i,m in enumerate(METHODS):
        report[m]={name:ci(scores[:,:,i,j]) for j,name in enumerate(
            ('mpjpe_mm','worst_frame_mm','tips_mm','pck10','bone_mae_mm','root_relative_mm'))}
        report[m]['by_gap']={n:ci(scores[:,k,i,0]) for k,n in enumerate(LENGTHS)}
        report[m]['delta_linear_mm']=ci(scores[:,:,i,0]-scores[:,:,0,0])
    report['linear_filter']={}
    for limit in (5,10,15):
        keep=(np.asarray(shifts)<=limit)&(np.array(LENGTHS)<=3)
        report['linear_filter'][limit]=dict(n=int(keep.sum()),coverage=float(keep.mean()),
            mpjpe_mm=float(scores[:,:,0,0][keep].mean()),worst_under10=float((scores[:,:,0,1][keep]<10).mean()))
    for name,value in [('report',report),('examples',examples),('windows',rows)]:
        (OUT/f'{name}.json').write_text(json.dumps(value,indent=2,allow_nan=False))
    np.save(OUT/'errors.npy',scores)
    print(json.dumps(report))


if __name__=='__main__':
    run()
