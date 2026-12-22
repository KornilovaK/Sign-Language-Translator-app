import unittest
import torch
from architectures.graph_candidates import DynamicLinks,GraphCandidate


class GraphTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)

    def test_links(self):
        obj = DynamicLinks(32)
        x = torch.randn(2,5,47,32)
        mask = torch.ones(2,5,47,1,dtype=torch.bool)
        mask[0] = False
        mask[1,:,0] = False
        a = obj.weights(x,mask)
        self.assertTrue(torch.isfinite(a).all())
        self.assertFalse(a[0].any())
        self.assertFalse(a[1,:,0].any())
        self.assertFalse(a[1,:,:,0].any())
        torch.testing.assert_close(a[1,:,1:].sum(-1),torch.ones(5,12))
        self.assertFalse(torch.allclose(a[1,1],a[1,2]))

    def test_missing_and_padding(self):
        for name in ('graph','adaptive_gcn','multi_gcn'):
            model = GraphCandidate(11,torch.zeros(220),torch.ones(220),name).eval()
            x = torch.randn(2,7,353)
            x[:,:,220:225] = 1
            x[:,:,351:] = 1
            x[0,:,220:225] = 0
            x[1,1:4,351] = 0
            lengths = torch.tensor([4,7])
            out = model(x,lengths)
            self.assertTrue(torch.isfinite(out).all())
            x[0,:,:220] = 150
            x[0,:,225:351] = -70
            x[1,1:4,225:288] = 900
            x[0,4:] = 100
            torch.testing.assert_close(out,model(x,lengths))
            torch.testing.assert_close(out[0],model(x[:1,:4],lengths[:1])[0],atol=1e-5,rtol=1e-4)
            out.sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
