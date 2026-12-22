import unittest
import numpy as np
from preprocessing.world_fill import fill,estimate


class WorldFillTest(unittest.TestCase):
    def setUp(self):
        self.source = np.ones((6,2),int)
        self.source[1:4,0] = 2
        self.world = np.zeros((6,2,21,3))
        self.world[1:4,0] = np.nan
        self.world[4,0,:,0] = .008
        self.track = dict(source=self.source,world_present=self.source==1,
                          pose_supported=self.source>0,world_xyz=self.world,
                          image_xyz=np.zeros_like(self.world))

    def test_masks_and_hidden(self):
        out,added = fill(self.track,1.)
        np.testing.assert_equal(added,self.source==2)
        np.testing.assert_allclose(out[1:4,0,0,0],[.002,.004,.006])
        np.testing.assert_equal(out[~added],self.world[~added])
        self.assertTrue(np.isnan(self.world[added]).all())
        self.assertFalse(self.track['world_present'][added].any())

    def test_motion_and_pose(self):
        self.assertFalse(fill(self.track,1.,max_motion_mm=5)[1].any())
        self.track['pose_supported'][4,0] = False
        self.assertFalse(fill(self.track,1.)[1].any())

    def test_edges_and_missing(self):
        self.source[0,0] = 2
        self.source[2,1] = 0
        self.assertFalse(fill(self.track,1.)[1].any())

    def test_image_depth_ignored(self):
        im = np.random.default_rng(42).normal(size=(5,21,3))
        a,b = im[0].copy(),im[-1].copy()
        old = estimate(a,b,im,1.,'guided')
        im[:,:,2] += 100
        np.testing.assert_equal(old,estimate(a,b,im,1.,'guided'))
