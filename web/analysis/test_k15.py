import numpy as np
from analysis.k15 import K8,load_models,D
from analysis.k15_eval import infer
from analysis.test_kinematic import test_geometry


def verify():
    test_geometry()
    with np.load(D/'data.npz') as z:
        ix=[np.flatnonzero((z['length']==n)&z['val'])[0] for n in range(1,16)]
        x,b=z['features'][ix],z['base'][ix]
    p,s=infer(load_models(),x,b)
    q,r,keep=K8()(x,b)
    np.testing.assert_allclose(s['K8'],r,atol=1e-6)
    np.testing.assert_allclose(q[keep],p['K1'][keep],atol=1e-5)
    assert (q[~keep]==0).all()
    assert np.array_equal(keep,(x[:,:,0]>0)&(r[:,None]<=.1))


if __name__=='__main__':
    verify()
