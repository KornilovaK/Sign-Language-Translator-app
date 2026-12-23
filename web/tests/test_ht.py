import unittest
import torch
import numpy as np
from architectures.confidence_transformer import transformer, MODES
from architectures.skeleton_candidates import candidate


class TestHT(unittest.TestCase):
    def test_policies(self):
        x = torch.zeros(1,3,373)
        x[...,225:351] = 2.
        x[...,351:353] = 1.
        x[...,353] = 1.
        x[0,:,355] = torch.tensor([.1,.9,1.])
        mean, std = np.zeros(225),np.ones(225)
        for name in MODES:
            torch.manual_seed(122)
            net = transformer(name,12,mean,std).eval()
            z,extra = net.model.input.encode(x)
            self.assertTrue(torch.equal(z[...,288:351],x[...,288:351]))
            self.assertTrue(torch.equal(z[...,:225],x[...,:225]))
            expect = {'HT0':[0.,0.,0.], 'HT4':[0.,2.,2.], 'HT5w':[.2,1.8,2.]}
            torch.testing.assert_close(z[0,:,225],torch.tensor(expect.get(name,[2.,2.,2.])))
            self.assertEqual(bool(extra[...,2:].any()),name=='HT5')
            if name=='HT0':
                torch.manual_seed(122)
                base = candidate('attention',12,mean,std).eval()
                clean = x[...,:353].clone()
                clean[...,225:288] = 0
                clean[...,351] = 0
                lengths = torch.tensor([3])
                with torch.no_grad():
                    torch.testing.assert_close(net(x,lengths),base(clean,lengths),rtol=0,atol=0)
