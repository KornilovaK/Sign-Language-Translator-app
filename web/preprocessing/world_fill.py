"""Small offline world-coordinate proposals for source=2, never for raw gaps."""
import numpy as np


def estimate(left, right, image, aspect, method='linear', *, max_gap=3):
    """Only observed world endpoints and an image track including endpoints."""
    n = len(image)-2
    if not 1 <= n <= max_gap or aspect <= 0 or image.shape != (n+2,21,3):
        raise ValueError(f'expected a bounded 1-{max_gap} frame gap')
    if not all(a.shape==(21,3) and np.isfinite(a).all() for a in (left,right,*image)):
        raise ValueError('invalid landmarks')
    t = np.arange(1,n+1)[:,None,None]/(n+1)
    base = left*(1-t)+right*t
    if method=='linear':
        return base
    if method!='guided':
        raise ValueError(method)
    # Estimate the local metre/image scale from the two paired anchors only.
    # The old image z is never interpreted as metric depth.
    xy = image[...,:2]*[aspect,1.]
    xy -= xy.mean(axis=1,keepdims=True)
    bounds = np.stack([left,right])[...,:2]
    bounds = bounds-bounds.mean(axis=1,keepdims=True)
    a = xy[[0,-1]]
    scale = np.sum(a*bounds,axis=(1,2))/np.maximum(np.sum(a*a,axis=(1,2)),1e-9)
    if np.min(scale)<=0:
        return base
    residual = xy[1:-1]-(xy[0]*(1-t)+xy[-1]*t)
    base[...,:2] += .5*residual*(scale[0]*(1-t)+scale[1]*t)
    return base


def gaps(track):
    for side in (0,1):
        missing = track['source'][:,side]==2
        for l,b in np.flatnonzero(np.diff(np.r_[False,missing,False])).reshape(-1,2):
            if l==0 or b==len(missing) or b-l>3:
                continue
            idx = [l-1,b]
            if not (track['world_present'][idx,side].all()
                    and (track['source'][idx,side]==1).all()
                    and track['pose_supported'][l-1:b+1,side].all()):
                continue
            yield l,b,side


def fill(track,aspect,method='linear',max_motion_mm=10.):
    world = track['world_xyz'].copy()
    imputed = np.zeros_like(track['world_present'],dtype=bool)
    for l,b,s in gaps(track):
        left,right = track['world_xyz'][[l-1,b],s]
        if np.linalg.norm(left-right,axis=1).mean()*1000 > max_motion_mm:
            continue
        world[l:b,s] = estimate(left,right,track['image_xyz'][l-1:b+1,s],aspect,method)
        imputed[l:b,s] = True
    return world,imputed
