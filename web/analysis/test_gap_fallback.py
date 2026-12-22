import unittest
import numpy as np
from analysis.gap_fallback import candidates


class FallbackTest(unittest.TestCase):
    def setUp(self):
        self.pose = np.zeros((12,2,2))
        self.pose[:,1,0] = 1
        self.pose[:,:,1] = np.arange(12)[:,None]/12
        self.hands = np.repeat(self.pose[:,:,None],21,axis=2)
        self.seen = np.ones((12,2),bool)
        self.seen[3:5,0] = False
        self.seen[4:7,1] = False
        self.hands[~self.seen] = np.nan
        self.valid = np.ones(12,bool)
        self.data = (self.valid,None,self.hands,self.pose,self.seen,np.ones(12))

    def test_changed_mask(self):
        parts = candidates(self.data,3,7)
        self.assertEqual([(l,s,len(x)) for l,s,x,_ in parts],[(3,0,2),(4,1,3)])
        for l,s,x,f in parts:
            self.assertTrue(np.isfinite(f).all())
            np.testing.assert_allclose(x[:,0],self.pose[l:l+len(x),s])
        self.assertTrue(np.isnan(self.hands[~self.seen]).all())

    def test_missing_pose_and_edges(self):
        self.assertFalse(candidates(self.data,0,7))
        self.assertFalse(candidates(self.data,3,12))
        self.valid[5] = False
        self.assertFalse(candidates(self.data,3,7))

    def test_ambiguous(self):
        self.pose[2,1] = self.pose[2,0]
        self.assertFalse(candidates(self.data,3,7))
