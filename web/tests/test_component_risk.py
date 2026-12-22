import unittest
import numpy as np
from analysis.component_risk import distances, metrics, PARTS


class ComponentTest(unittest.TestCase):
    def test_fingers_padding_and_depth(self):
        d = np.zeros((2,3,21,3))
        d[0,0,5:9,2] = 21
        d[0,1:] = 1000
        d[1,1,0,:2] = [3,4]
        out = distances(d,np.array([1,2]))
        self.assertEqual(out.shape,(2,len(PARTS)))
        np.testing.assert_allclose(out[0],[4,0,0,21,0,0,0,0,4])
        np.testing.assert_allclose(out[1],[5/21,5,0,0,0,0,0,5/21,0])

    def test_ties(self):
        r = metrics(np.array([True,False]),np.array([.1,.1]))
        self.assertEqual(r['aurc'],.5)
        self.assertEqual(r['accepted'],2)
