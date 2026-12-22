import unittest
import numpy as np
from analysis.loss_extended import EXTRA,transform,jobs
from analysis.recovery_mix import BASE,candidates,evaluate


class RecoveryMixTest(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(len(set(u for u,_ in BASE+jobs())),700)
        frame = np.random.default_rng(3).integers(0,256,(64,80,3),dtype=np.uint8)
        original = frame.copy()
        for mode in EXTRA:
            new = transform(frame,mode,np.array([32,30]),np.array([12,7]))
            self.assertEqual(new.shape,frame.shape)
            self.assertFalse(np.array_equal(new,frame))
        np.testing.assert_equal(original,frame)

    def test_boundaries(self):
        conf = np.ones((11,2),bool)
        conf[4] = False
        for weighted in (True,False):
            rows = list(candidates(np.full_like(conf,.5,dtype=float),conf,np.random.default_rng(1),weighted))
            self.assertEqual(len(rows),6)
            for l,s,n in rows:
                self.assertTrue(conf[l-1:l+n+1,s].all())

    def test_hidden_values(self):
        w = np.random.default_rng(13).normal(size=(7,2,21,3))*.01
        original = dict(world_xyz=w.copy())
        seen = np.ones((7,2),bool)
        seen[2:5,0] = False
        trial = dict(world_xyz=w,pose_supported=np.ones_like(seen),world_present=seen,
                     source=np.where(seen,1,2),image_xyz=np.zeros_like(w))
        args = (original,trial,2,0,3,1.,np.zeros((7,33,3)))
        before = evaluate(*args)
        w[2:5,0] = np.nan
        after = evaluate(*args)
        for x,y in zip(before,after):
            np.testing.assert_equal(x,y)
            self.assertTrue(np.isfinite(y).all())
