import unittest
import numpy as np
from analysis.loss_video import damage, MODES
from analysis.loss_model import onset
from analysis.loss_compare import events,distance


class TestLoss(unittest.TestCase):
    def test_damage(self):
        a = np.random.default_rng(4).integers(256,size=(40,60,3),dtype='uint8')
        original = a.copy()
        for mode in MODES:
            b = damage(a,mode)
            self.assertEqual(a.shape,b.shape)
            self.assertFalse(np.array_equal(a,b))
        np.testing.assert_equal(a,original)

    def test_start_and_censor(self):
        a = np.ones((6,2),bool)
        seen = a.copy()
        seen[1:3,0] = False
        seen[-1,1] = False
        ok = onset(a,seen,seen)
        self.assertFalse(ok[0].any())
        self.assertEqual(list(events(ok,seen,seen,a,a)),[(1,0,2),(5,1,0)])
        ref = a.copy()
        ref[2,0] = False
        self.assertEqual(list(events(ok,seen,seen,a,ref))[0],(1,0,0))

    def test_ambiguous(self):
        a = np.ones((3,2),bool)
        seen = a.copy()
        seen[1,0] = False
        conf = seen.copy()
        conf[1,1] = False
        self.assertFalse(onset(a,seen,conf)[1].any())

    def test_weighting(self):
        ref = np.array([[0.],[0.],[1.]])
        x = np.array([[0.],[1.]])
        self.assertAlmostEqual(distance(ref,x,[1],[2,1])[0],0.)
