import unittest
import torch
from architectures.confidence_gcn import ConfidenceGCN
from training.series_f import MODELS


class ConfidenceTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = torch.randn(2,6,373)
        self.x[...,220:225] = 1
        self.x[...,351:353] = 1
        self.x[...,353:] = 0
        self.x[:,1,353] = 1
        self.x[:,1,355:364] = 1
        self.l = torch.tensor([4,6])

    def model(self,arm):
        torch.manual_seed(22)
        return ConfidenceGCN(9,torch.zeros(220),torch.ones(220),MODELS[arm]).eval()

    def test_controls_and_padding(self):
        ref = self.model('F1')(self.x,self.l)
        for arm in ('F1','F2','F3','F4'):
            net = self.model(arm)
            pred = net(self.x,self.l)
            torch.testing.assert_close(pred,ref)
            torch.testing.assert_close(pred[0],net(self.x[:1,:4],self.l[:1])[0],atol=1e-5,rtol=1e-4)
            pred.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_rejection_and_sender(self):
        x = self.x
        x[:,1,358] = .2  # index finger
        x[:,1,363] = .8  # depth
        h,_,_,_ = self.model('F2').encode(x,self.l)
        self.assertFalse(h[:,1,5:9,5:8].any())
        self.assertFalse(h[:,1,:21,7].any())
        self.assertTrue(h[:,1,9,5:7].any())
        _,_,_,w = self.model('F4').encode(x,self.l)
        self.assertTrue((w[:,1,5:9]==.2).all())
        self.assertTrue((w[:,1,21:]==1).all())
        net = self.model('F0')
        out = net(x,self.l)
        x[:,1,225:288] = 999
        torch.testing.assert_close(out,net(x,self.l))
