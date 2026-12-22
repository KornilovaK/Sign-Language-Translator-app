import unittest
import numpy as np
from analysis.world_controls import predict, FEATURES
from analysis.world_risk import match


class RiskTest(unittest.TestCase):
    def test_offset_and_depth(self):
        rng = np.random.default_rng(123)
        image = rng.normal(size=(4,21,3))*.01
        pose = np.zeros((4,33,3))
        pose[:,11,0] = .25
        a,b = image[[0,3]].copy()
        x,p = predict(a,b,image,1.,pose,0)
        self.assertEqual(len(x),len(FEATURES))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_equal(p[0,:,:,:2],p[1,:,:,:2])
        self.assertGreater(np.abs(p[0,:,:,2]-p[1,:,:,2]).sum(),0)
        image[:,:,2] += np.arange(4)[:,None]
        np.testing.assert_allclose(p,predict(a,b,image,1.,pose,0)[1],atol=1e-10)

    def test_matching(self):
        x = np.ones((6,len(FEATURES)))
        x[[0,3],0] = 2
        signer = np.array([0,1,1,2,2,3])
        real = np.arange(6)<3
        selected = match(x,real,signer)
        self.assertEqual(len(set(selected)),3)
        self.assertFalse(real[selected].any())
        self.assertTrue((signer[selected]!=signer[real]).all())
        np.testing.assert_equal(x[selected,0],x[real,0])
