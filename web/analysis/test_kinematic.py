import numpy as np
from analysis.kinematic import interpolate,constrain,anchors,bones,norm
from analysis.k_eval import metrics


def test_geometry():
    a=np.random.default_rng(9).normal(size=(21,3))
    a-=a[[0,5,9,13,17]].mean(0)
    x=np.zeros((1,3,265),'f')
    x[0,:,0]=[.25,.5,.75]
    def turn(t):
        c,s=np.cos(t),np.sin(t)
        return a@np.array([[c,s,0],[-s,c,0],[0,0,1]])
    x[0,0,13:139]=np.stack([a,turn(np.pi/2)]).ravel()
    q,r=interpolate(x)
    np.testing.assert_allclose(q[0,1],turn(np.pi/4),atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(r),1,atol=1e-5)
    np.testing.assert_allclose(norm(bones(constrain(x,q*.8))),norm(bones(q)),atol=1e-5)
    np.testing.assert_allclose(metrics(q,q,np.array([3])),0,atol=1e-4)
