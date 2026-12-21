import unittest
import numpy as np
from analysis.recovery_quality import mask_window, corrupt, fit, predict, distance


class RecoveryQualityTests(unittest.TestCase):
    def setUp(self):
        self.h = np.ones((9, 2, 21, 2))
        self.m = np.ones((9, 3), bool)

    def test_mask_one(self):
        for n in (1, 3, 5):
            a, b = mask_window(self.h, self.m, 4, n, 1)
            self.assertEqual((~b).sum(), n)
            self.assertFalse(a[~b[:, 1], 1].any())
            self.assertTrue(a[:, 0].all() and b[:, 2].all())
        self.assertTrue(self.h.all() and self.m.all())

    def test_boundary(self):
        a, b = mask_window(self.h, self.m, 0, 5)
        self.assertFalse(a[:3].any() or b[:3, :2].any())
        self.assertTrue(a[3:].all() and b[3:].all())

    def test_swap(self):
        x = self.h[0].copy()
        x[0] = 0
        y = corrupt(x, 'swap', np.random.default_rng(1))
        self.assertEqual(distance(y, x), 0)
        self.assertFalse(np.array_equal(y, x))

    def test_model(self):
        model = fit([dict(x=[v]*6, error=0 if v else .2) for v in [0, 1]*10])
        self.assertGreater(predict(model, [1]*6), predict(model, [0]*6))
