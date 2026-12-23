"""CPU latency from paired anchors, after tracking and hand assignment."""
import json
import time
import numpy as np
import torch
from analysis.kinematic import K,Inference
from analysis.learn_xyz import interval
from analysis.world_controls import predict


def single(model,k,left,right,image,aspect,pose,side,n):
    image,pose=image[:n+2],pose[:n+2]
    if k==0:
        f,p=predict(left,right,image,aspect,pose,side)
        return p[int(f[1]>=15)]*1000
    if k in (2,3):
        x=np.zeros((1,3,265),'f')
        x[0,0,13:139]=np.stack([left,right]).ravel()*1000
        x[0,:n,0]=np.arange(1,n+1)/(n+1)
        return model(k,x,None)[0,:n]
    world=np.zeros((n+2,2,21,3),'f')
    world[[0,-1],side]=left,right
    im=np.zeros_like(world)
    im[:,side]=image
    a=dict(world_xyz=world,image_xyz=im)
    x,b,_=interval(a,a,1,side,n,aspect,pose)
    out=model(k,x[None],b[None])
    if k==7:
        return out[0][0,:n] if out[1][0]<=.10 else None
    return out[0,:n]


if __name__=='__main__':
    torch.set_num_threads(1)
    model=Inference(0)
    d=dict(np.load(K/'raw.npz'))
    probe=dict(np.load(K/'probe.npz'))
    rows=list(zip(*d.values()))
    rng=np.random.default_rng(921)
    times=np.empty((len(rows),8))
    for i,j in enumerate(np.r_[np.arange(15),rng.permutation(len(rows))]):
        for k in rng.permutation(8):
            start=time.perf_counter_ns()
            out=single(model,int(k),*rows[j])
            if i>=15:
                times[i-15,k]=(time.perf_counter_ns()-start)/1e6
            if i<15 and out is not None:
                ref=model(int(k),probe['features'][j:j+1],probe['base'][j:j+1])
                np.testing.assert_allclose(out,(ref[0] if k==7 else ref)[0,:len(out)],atol=.001)
    stats=np.percentile(times,[50,95],axis=0).T
    print(stats)
    (K/'latency.json').write_text(json.dumps(stats.tolist(),indent=2))
