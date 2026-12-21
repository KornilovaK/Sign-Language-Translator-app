import unittest
import numpy as np
from analysis.contact_v2 import check


class GateTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((2,21,2))
        self.x[1,:,0]=.5
        self.x[:,:,1]=np.linspace(0,.3,21)
        self.h=np.repeat(self.x[None],5,axis=0)
        self.m=np.ones((5,2),bool)

    def reasons(self):
        return check(self.x,self.h,self.m,2,self.x[:,0])[0]

    def test_mask_and_swap(self):
        self.h[2]=np.nan
        self.h[3]=self.h[3,::-1]
        self.assertEqual(self.reasons(),[])

    def test_no_context(self):
        self.m[:]=False
        self.assertIn('no_context',self.reasons())

    def test_bone_outlier(self):
        self.x[0,20]=2
        self.assertIn('geometry',self.reasons())

    def test_motion(self):
        self.h[:,:, :,1]+=.22
        self.assertIn('trajectory',self.reasons())
