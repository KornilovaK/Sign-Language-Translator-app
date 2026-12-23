import unittest
import torch
from architectures.gt import GT,TransformerTasks,interaction
from architectures.skeleton_candidates import candidate


class TestGT(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x=torch.zeros(1,16,353)
        self.x[...,220:225]=1
        self.x[...,351:353]=1
        self.x[...,252]=1
        self.x[...,315]=1
        self.x[...,168:210:2]=2
        self.stats=torch.zeros(225),torch.ones(225)
        self.l=torch.tensor([16])

    def test_stationary_support_unknown(self):
        self.x[...,168:210:2]=.04
        r=interaction(self.x,self.l,*self.stats)
        self.assertFalse(r['activity'][1].any())
        self.assertTrue(r['near'][0].eq(1).all())

    def test_independent_motion_and_missing(self):
        self.x[0,:,126:168:2]=torch.arange(16)[:,None]*.06
        value,mask=interaction(self.x,self.l,*self.stats)['activity']
        self.assertTrue(mask.all())
        self.assertTrue(value[...,0].eq(1).all() and value[...,1].eq(0).all())
        self.x[:,4:10,220]=0
        value,mask=interaction(self.x,self.l,*self.stats)['activity']
        self.assertFalse(mask[:,2:5].any())

    def test_fingers_and_padding(self):
        self.x[0,:,237:288:12]=torch.arange(16)[:,None]*.12
        r=interaction(self.x,self.l,*self.stats)
        self.assertTrue(r['activity'][0][...,0].eq(1).all())
        padded=torch.cat([self.x,torch.ones(1,5,353)*99],1)
        for key,v in interaction(padded,self.l,*self.stats).items():
            torch.testing.assert_close(v,r[key])

    def test_control_and_heads(self):
        x=torch.randn(2,16,353)
        x[...,220:225]=1
        x[...,351:353]=1
        l=torch.tensor([16,13])
        torch.manual_seed(92)
        base=candidate('attention',9,*self.stats).eval()
        for key,tasks in GT.items():
            torch.manual_seed(92)
            net=TransformerTasks(9,*self.stats,key,list(range(9))).eval()
            z,aux=net.supervised(x,l,torch.tensor([1,2]))
            torch.testing.assert_close(z,base(x,l))
            self.assertEqual(set(aux),set(tasks))
            (z.mean()+sum(aux.values())).backward()
            self.assertTrue(all(torch.isfinite(v) for v in aux.values()))
            self.assertTrue(all(h.weight.grad is not None for h in net.heads.values()))
