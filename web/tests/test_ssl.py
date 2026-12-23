import unittest
import torch
from training.pretrain_ssl import hide,MODES


class TestMask(unittest.TestCase):
    def test_no_leakage(self):
        for mode in MODES:
            x = torch.ones(4,30,353)
            x[0,:,220:222] = 0
            l = torch.tensor([30,18,24,1])
            z,m = hide(x,l,mode,torch.Generator().manual_seed(19))
            self.assertFalse(m[0].any())
            self.assertTrue(m[1:].flatten(1).any(1).all())
            self.assertFalse(m[1,18:].any())
            if mode=='hand':
                self.assertFalse(m.all(-1).any())
            for a,b in ((0,126),(126,210),(220,222),(222,224),(225,351),(351,353)):
                self.assertFalse(z[...,a:b].reshape(4,30,2,-1)[m].any())
            self.assertTrue(z[...,210:220].all())
