import unittest
import torch
import numpy as np
from analysis.sequence_eval import METHODS, classic, ROOT, OUT
from analysis.sequence_nets import inputs, Net


class SequenceTests(unittest.TestCase):
    def test_hidden_data(self):
        rng=np.random.default_rng(42)
        h=rng.normal(size=(8,11,21,2)).astype('f')
        w=rng.normal(size=(8,11,2)).astype('f')
        for r in range(1,6):
            changed=h.copy()
            changed[:,6-r:5+r]=np.nan
            for name in METHODS[:-3]:
                orig=classic(name,h,w,r)
                self.assertEqual(orig.shape,(8,2*r-1,21,2))
                np.testing.assert_allclose(orig,classic(name,changed,w,r),equal_nan=False)
            def batch(a):
                return inputs(torch.from_numpy(a),torch.from_numpy(w),torch.full((8,),r))
            for a,b in zip(batch(h),batch(changed)):
                torch.testing.assert_close(a,b)

    def test_shapes(self):
        for kind in METHODS[-3:]:
            self.assertEqual(Net(kind)(torch.zeros(3,11,89)).shape,(3,11,21,2))

    def test_two_endpoints(self):
        h=np.random.default_rng(0).normal(size=(3,11,21,2)).astype('f')
        for method in ['PCHIP','Spline']:
            np.testing.assert_allclose(classic(method,h,None,5),classic('Linear',h,None,5))

    @unittest.skipUnless((ROOT/'Linear-errors.npy').exists(),'local data required')
    def test_reference(self):
        e=np.load(ROOT/'Linear-errors.npy')
        with np.load(OUT/'samples.npz') as d:
            previous=d['error'].reshape(-1,5,3)
        for i in range(5):
            np.testing.assert_allclose(e[:,i,:2,i],previous[:,i,:2],atol=2e-6)
