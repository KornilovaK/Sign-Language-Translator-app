"""Produce a copy of a normalized-image sequence for *verified* orientations only.
For ambiguous clips no anatomical assertion is made. Never apply to world coordinates.
"""
import numpy as np
from signscope.tracking import track

POSE_MIRROR=[0,4,5,6,1,2,3,8,7,10,9,12,11,14,13,16,15,18,17,20,19,22,21,24,23,26,25,28,27,30,29,32,31]


def orient(h,p,m,mirror):
    if type(mirror) is not bool:
        raise ValueError('Orientation must be explicitly verified before normalization')
    h,p,m=h.copy(),p.copy(),m.copy()
    if mirror:
        h=h[:,::-1].copy()
        m[:,:2]=m[:,:2][:,::-1]
        p=p[:,POSE_MIRROR].copy()
        h[...,0]=np.where(m[:,:2,None],1-h[...,0],h[...,0])
        p[...,0]=np.where(m[:,2,None],1-p[...,0],p[...,0])
    return h,p,m


def propose(h,p,m,aspect,mirror):
    h,p,m=orient(h,p,m,mirror)
    flips=track(h,p,m,aspect)
    # Return a proposed mapping only. Review crossing and overlap frames first.
    return h,p,m,flips
