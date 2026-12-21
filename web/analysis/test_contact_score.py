import unittest
import numpy as np
from analysis.contact_score import align,consensus,distance,interp,valid


class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((2,21,2))
        self.x[1,:,0]=.25
        self.x[:,:,1]=np.linspace(0,.3,21)
        self.w=self.x[:,0]

    def test_order(self):
        self.assertEqual(distance(self.x,self.x[::-1]),0)
        np.testing.assert_allclose(align(self.x[::-1],self.w),self.x)

    def test_duplicate(self):
        self.assertFalse(valid(self.x[[0,0]],self.w))
        self.assertTrue(valid(self.x,self.w))

    def test_votes(self):
        self.assertIsNone(consensus({'low':self.x,'wide':self.x},self.w))
        np.testing.assert_allclose(consensus({'low':self.x,'lite':self.x},self.w),self.x)

    def test_masking(self):
        old=np.stack([self.x,self.x*0+123,self.x[::-1]])
        m=np.ones((3,3),bool)
        np.testing.assert_allclose(interp(old,m,1),self.x)
        m[1]=False
        np.testing.assert_allclose(interp(old,m,1),self.x)
        m[0]=False
        self.assertIsNone(interp(old,m,1))
