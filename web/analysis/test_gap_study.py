import unittest
import numpy as np
from analysis.gap_study import candidate, LENGTHS
from analysis.gap_models import cluster_auc


class GapTests(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(4).random((11,2,21,2))
        self.w = self.a[:,:,0].copy()

    def test_hidden_points_never_enter_features(self):
        for length in LENGTHS:
            for mode in ('0','1','both'):
                a = self.a.copy()
                r = length//2
                a[5-r:6+r, slice(None) if mode=='both' else int(mode)] += 11
                orig = candidate(self.a,self.w,length,mode)
                changed = candidate(a,self.w,length,mode)
                np.testing.assert_allclose(orig[0],changed[0])
                self.assertEqual(orig[1],changed[1])
                self.assertGreater(changed[2],orig[2])

    def test_linear_motion(self):
        a = self.a[0]+np.arange(11)[:,None,None,None]*.01
        for l in LENGTHS:
            self.assertLess(candidate(a,self.w,l,'both')[2],1e-10)

    def test_cluster_ties(self):
        y = np.array([1,0,1,0],bool)
        s = np.array([1.,1.,.5,0.])
        g = np.array([0,0,1,1])
        auc = cluster_auc(y,s,g,np.array([[1,1],[2,0],[0,2]]))
        np.testing.assert_allclose(auc,[.625,.5,1.])
