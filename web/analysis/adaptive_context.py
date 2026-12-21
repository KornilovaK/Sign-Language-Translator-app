"""Change only visible context; keep the original held-out network weights frozen."""
import numpy as np
import torch
from analysis.adaptive_data import ROOT, DEST, SIZES
from analysis.sequence_eval import classic, METHODS
from analysis.sequence_nets import Net, inputs


def evaluate(size,context,pose,fold):
    mid=size//2
    sl=slice(20-mid,21+mid)
    keep=np.isfinite(context[:,sl]).all((1,2,3,4))
    h=context[keep,sl].transpose(0,2,1,3,4).reshape(-1,size,21,2)
    w=pose[keep,sl].transpose(0,2,1,3).reshape(-1,size,2)
    errors=np.full((len(h)//2,5,3,9,len(METHODS)),np.nan,dtype='f')
    groups=fold[keep].repeat(2)
    for k,name in enumerate(METHODS):
        for f in range(5):
            ids=np.flatnonzero(groups==f)
            if name in METHODS[-3:]:
                model=Net(name)
                model.load_state_dict(torch.load(ROOT/f'{name}-{f}.pt',map_location='cpu',weights_only=True))
                model.eval()
            for i in range(0,len(ids),256):
                idx=ids[i:i+256]
                a,b=h[idx],w[idx]
                for j in range(5):
                    s=slice(mid-j,mid+j+1)
                    if name in METHODS[-3:]:
                        x,guide,_=inputs(torch.from_numpy(a),torch.from_numpy(b),torch.full((len(idx),),j+1))
                        pred=(guide+model(x))[:,s].numpy()
                    else:
                        pred=classic(name,a,b,j+1)
                    err=np.linalg.norm(pred-a[:,s],axis=-1).mean(-1).reshape(-1,2,2*j+1)
                    errors[idx[::2]//2,j,:,:2*j+1,k]=np.concatenate([err,err.max(1,keepdims=True)],1)
    assert np.isfinite(errors).sum()==keep.sum()*75*len(METHODS)
    np.savez(DEST/f'context-{size}.npz',keep=keep,mean=np.nanmean(errors,3),peak=np.nanmax(errors,3))
    print(size,keep.sum(),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    c=dict(np.load(DEST/'context.npz'))
    with torch.no_grad():
        for size in SIZES[1:]:
            evaluate(size,c['hands'],c['wrists'],np.load(ROOT/'windows.npz')['fold'])
