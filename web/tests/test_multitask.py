import unittest
import torch
from architectures.multitask import MultiTask,targets,MODELS


class TestG(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = torch.randn(2,10,353)
        self.x[...,220:225] = 1
        self.x[...,351:] = 1
        self.l = torch.tensor([7,10])
        self.stats = torch.zeros(225),torch.ones(225)

    def test_targets(self):
        x = torch.zeros(1,8,353)
        x[...,220:225] = 1
        x[...,351:] = 1
        x[...,225:288:3] = torch.arange(21)
        x[...,168] = 1
        x[:,2,220] = 0
        out = targets(x,torch.tensor([8]),*self.stats)
        self.assertEqual(out['shape'][0][0,0,0].item(),1)
        self.assertEqual(out['relation'][0][0,0,0].item(),1)
        self.assertFalse(out['relation'][1][0,2].any())
        self.assertFalse(out['motion'][1][0,2:4,:2].any())
        self.assertFalse(out['shape'][1][0,:,5:].any())

    def test_ablation(self):
        for arm in MODELS:
            torch.manual_seed(581)
            net = MultiTask(9,*self.stats,arm).eval()
            logits,aux = net.supervised(self.x,self.l)
            if arm=='G0':
                ref = logits.detach()
            torch.testing.assert_close(logits,ref)
            torch.testing.assert_close(logits,net(self.x,self.l))
            self.assertEqual(set(aux),set(MODELS[arm]))
            (logits.mean()+sum(aux.values())).backward()
            for key in aux:
                self.assertTrue(net.heads[key].weight.grad.abs().sum()>0)
            if aux:
                x = self.x.clone()
                x[0,7:] = 50
                _,other = net.supervised(x,self.l)
                torch.testing.assert_close(aux,other)
                _,empty = net.supervised(torch.zeros_like(x),self.l)
                self.assertTrue(all(v.item()==0 for v in empty.values()))
