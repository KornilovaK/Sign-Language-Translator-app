import unittest
import numpy as np
import torch
from training.rt_damage import Damage
from training.rt_aux import PairedLoss
from architectures.skeleton_candidates import candidate


class TestPairs(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        self.net=candidate('attention',12,np.zeros(225),np.ones(225))
        self.lengths=torch.tensor([9,13])
        self.x=torch.randn(2,13,353)
        self.x[:,:,220:225]=1
        self.x[:,:,351:]=1
        self.clean=self.x[0,:9].clone()
        self.x[0,3:5,220]=0
        self.rows=[{'_clean':self.clean},{}]

    def test_only_synthetic_valid_targets(self):
        aux=PairedLoss('RT8')
        self.net.eval()
        self.clean[3:5,351]=0
        _,loss=aux(self.net,self.x,self.lengths,self.rows)
        self.assertEqual(loss['world'].item(),0.)
        self.assertGreater(loss['body'].item(),0.)
        self.clean[0,126:168]+=100
        self.clean[3:5,168:210]+=100
        _,other=aux(self.net,self.x,self.lengths,self.rows)
        torch.testing.assert_close(loss['body'],other['body'])
        aux.penalty(loss).backward()
        self.assertGreater(aux.decode.weight.grad.abs().sum(),0)
        self.assertGreater(self.net.model.blocks[0].linear1.weight.grad.abs().sum(),0)

    def test_detached_teacher_and_no_pairs(self):
        aux=PairedLoss('RT9')
        self.clean.requires_grad_()
        self.net.train()
        _,loss=aux(self.net,self.x,self.lengths,self.rows)
        self.assertTrue(self.net.training)
        loss['consistency'].backward()
        self.assertIsNone(self.clean.grad)
        self.assertGreater(self.net.model.blocks[0].linear1.weight.grad.abs().sum(),0)
        self.assertEqual(aux(self.net,self.x,self.lengths,[{},{}])[1],{})

    def test_same_damage(self):
        for seed in range(40):
            views=[]
            for arm in ('RT6','RT7','RT8','RT9'):
                d=Damage(arm,dict(one=[2]*16,empty=[1]*16),np.zeros(225),np.ones(225))
                x=torch.ones(64,353)
                d(x,np.random.default_rng(seed))
                views.append(x)
            self.assertTrue(all(torch.equal(views[0],v) for v in views))
