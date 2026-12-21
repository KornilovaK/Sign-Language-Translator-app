import unittest
import numpy as np
from analysis.world_recovery import recover,errors,METHODS


class WorldTests(unittest.TestCase):
    def test_missing(self):
        a=np.ones((2,21,3))
        for x in [a[:0],a*np.nan]:
            with self.assertRaises(ValueError):
                recover(x,a,1)
        with self.assertRaises(ValueError):
            recover(a,a,0)

    def test_xyz(self):
        rng=np.random.default_rng(1)
        a=rng.normal(size=(2,21,3))
        b=a+1
        for n in (1,2,3):
            pred=recover(a,b,n)
            np.testing.assert_allclose(pred[0],a[-1]+(b[0]-a[-1])/(n+1),atol=1e-6)
            np.testing.assert_allclose(errors(pred,pred),[0,0,0,1,0,0])

    def test_constant_hand(self):
        a=np.random.default_rng(0).random((1,21,3)).repeat(2,0)
        for method in METHODS:
            np.testing.assert_allclose(recover(a,a,3,method),a[:1].repeat(3,0),atol=1e-6)
