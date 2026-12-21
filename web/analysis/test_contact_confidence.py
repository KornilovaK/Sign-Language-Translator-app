import unittest
import numpy as np
from analysis.contact_confidence import score


class ConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((2,21,2))
        self.x[1,:,0]=.5
        self.x[:,:,1]=np.linspace(0,.3,21)
        self.h=np.repeat(self.x[None],5,axis=0)
        self.m=np.ones((5,2),bool)

    def rank(self,points,methods=('base','full')):
        return score(points,{k:points for k in methods},self.x[:,0],self.h,self.m,2)['score']

    def test_no_target_leak(self):
        value=self.rank(self.x)
        self.h[2]=np.nan
        self.m[2]=False
        self.assertEqual(value,self.rank(self.x))

    def test_correlated_votes(self):
        self.assertEqual(self.rank(self.x,('base',)),self.rank(self.x,('base','low','wide')))
        self.assertGreater(self.rank(self.x),self.rank(self.x,('base',)))

    def test_motion_and_duplicates(self):
        self.assertLess(self.rank(self.x+.2),self.rank(self.x))
        self.assertLess(self.rank(self.x[[0,0]]),self.rank(self.x))

    def test_context_missing(self):
        self.m[:]=False
        self.assertTrue(0<self.rank(self.x)<1)
