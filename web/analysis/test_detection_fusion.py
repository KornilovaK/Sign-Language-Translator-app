import unittest
import numpy as np
from preprocessing.detection_fusion import fuse


class FusionTest(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((7,33,3))
        self.p[:,[11,15],0] = .25
        self.p[:,[12,16],0] = .75
        self.h = self.p[:,15:17,None].repeat(21,axis=2)
        self.m = np.ones((7,2),bool)
        self.v = self.m.copy()
        self.v[3,0] = False

    def run_case(self):
        return fuse(self.h,self.m,self.h[:,::-1],(self.h+1)[:,::-1],
                    self.v[:,::-1],self.p,np.ones(7,bool),1.)

    def test_pair_and_masks(self):
        out = self.run_case()
        self.assertEqual(out['source'][3].tolist(),[2,1])
        self.assertFalse(out['world_present'][3,0])
        self.assertFalse(out['world_xyz'][3,0].any())
        np.testing.assert_equal(out['world_xyz'][self.v],(self.h+1)[self.v])
        np.testing.assert_equal(out['image_xyz'],self.h)

    def test_ambiguous(self):
        self.p[3,15] = self.p[3,16]
        self.assertNotIn(2,self.run_case()['source'])

    def test_shape_disagreement(self):
        self.h[3,0,5:,1] = .5
        self.assertNotIn(2,self.run_case()['source'])

    def test_edges_and_long(self):
        for start,end in [(0,4),(1,5),(3,7)]:
            self.v[:] = True
            self.v[start:end,0] = False
            self.assertNotIn(2,self.run_case()['source'])
