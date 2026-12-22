"""Conservative image-only additions to VIDEO tracks. No implicit world synthesis."""
import numpy as np


def norm(a):
    return np.linalg.norm(a, axis=-1)


def align(xyz, present, pose, valid, scale, span):
    """Return a bijective detector permutation and a separate Pose agreement flag."""
    wrist = pose[:,15:17,:2]
    cost = norm((xyz[:,:,None,0,:2]-wrist[:,None])*scale)/span[:,None,None]
    cost = np.where(present[:,:,None],cost,0.)
    swap = cost[:,0,0]+cost[:,1,1] > cost[:,0,1]+cost[:,1,0]
    order = np.stack((swap,~swap),1).astype(int)
    t = np.arange(len(pose))[:,None]
    d = cost[t,order]
    same = np.stack((d[:,0,0],d[:,1,1]),1)
    other = np.stack((d[:,0,1],d[:,1,0]),1)
    seen = present[t,order]
    confident = seen & valid[:,None] & (same<.25) & (same+.04<other)
    return order,seen,confident


def fuse(old, old_seen, image, world, seen, pose, pose_seen, aspect):
    """Offline fusion. Inputs kept intact. 0 missing, 1 paired, 2 old image only."""
    t = np.arange(len(pose))[:,None]
    scale = np.array([aspect,1.])
    span = norm((pose[:,11,:2]-pose[:,12,:2])*scale)
    valid = pose_seen & (span>.05) & np.isfinite(pose[:,:17,:2]).all((1,2))
    span = np.where(valid,span,1.)
    ix,visible,conf = align(image,seen,pose,valid,scale,span)
    jx,_,old_ok = align(old,old_seen,pose,valid,scale,span)
    xy = image[t,ix].copy()
    xyz = world[t,ix].copy()
    xy[~visible] = 0
    xyz[~visible] = 0
    candidate = old[t,jx]
    source = visible.astype('uint8')
    # A single ambiguous observation cannot support adding a second hand.
    allowed = (~visible & old_ok & (visible.sum(1)<old_seen.sum(1))[:,None]
               & (~visible | conf).all(1)[:,None])
    distinct = norm((candidate[:,:,0,:2]-xy[:,::-1,0,:2])*scale) > .09*span[:,None]
    allowed &= distinct | ~visible[:,::-1]
    both_absent = ~visible.any(1)
    apart = norm((candidate[:,0,0,:2]-candidate[:,1,0,:2])*scale) > .09*span
    allowed[both_absent & old_seen.all(1) & ~apart] = False
    for side in (0,1):
        bounds = np.flatnonzero(np.diff(np.r_[False,~visible[:,side],False])).reshape(-1,2)
        for l,b in bounds:
            if l==0 or b==len(pose) or b-l>3 or not allowed[l:b,side].all():
                continue
            if not (conf[l-1,side] and conf[b,side]):
                continue
            # Interpolate in the moving wrist frame. Never use filled points as anchors.
            a = xy[[l-1,b],side,:,:2] - pose[[l-1,b],15+side,None,:2]
            u = np.arange(1,b-l+1)[:,None,None]/(b-l+1)
            expected = a[0]*(1-u)+a[1]*u + pose[l:b,15+side,None,:2]
            delta = norm((candidate[l:b,side,:,:2]-expected)*scale)/span[l:b,None]
            if not (delta.mean(1)<=.08).all() or not (delta.max(1)<=.18).all():
                continue
            xy[l:b,side] = candidate[l:b,side]
            source[l:b,side] = 2
    return dict(image_xyz=xy,world_xyz=xyz,present=source>0,world_present=visible,
                source=source,pose_supported=conf|(source==2),new_index=ix,old_index=jx)
