import unittest
import numpy as np
from analysis.adaptive_inner import partition
from analysis.adaptive_select import features
from analysis.adaptive_report import pick
from analysis.sequence_eval import classic


class TestAdaptive(unittest.TestCase):
    def test_nested(self):
        for f in range(5):
            a,b=partition(f)
            self.assertEqual(sorted(a+b+(f,)),list(range(5)))

    def test_no_hidden_features(self):
        rng=np.random.default_rng(4)
        h=rng.normal(size=(10,11,21,2)).astype('f')
        w=rng.normal(size=(10,11,2)).astype('f')
        for r in range(1,6):
            c=h.copy()
            c[:,6-r:5+r]=np.nan
            np.testing.assert_allclose(features(h,w,r),features(c,w,r),equal_nan=False)

    def test_long(self):
        rng=np.random.default_rng(11)
        for size in (21,31,41):
            h=rng.normal(size=(2,size,21,2)).astype('f')
            t=size//2
            h[:,t-4:t+5]=np.nan
            for method in ('Kalman','PCHIP','Spline'):
                result=classic(method,h,None,5)
                self.assertTrue(np.isfinite(result).all())
                self.assertEqual(result.shape,(2,9,21,2))

    def test_whole_gap(self):
        errors=np.array([[[0.,3.],[2.,0.]]])
        mean=errors.mean(1)
        self.assertEqual(pick(mean,mean.argmin(-1))[0],1.)
