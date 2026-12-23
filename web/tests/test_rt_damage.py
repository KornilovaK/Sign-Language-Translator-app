import unittest
import numpy as np
import torch
from training.rt_damage import Damage, ARMS


class TestDamage(unittest.TestCase):
    def policy(self, arm):
        return Damage(arm,{'one':[2]*16,'empty':[1]*16},np.zeros(225),np.ones(225))

    def test_synchronized_mask(self):
        for empty in (False,True):
            clip=torch.ones(64,353)
            self.policy('RT3')(clip,np.random.default_rng(12),(empty,12))
            missing=~clip[:,220:222].bool()
            ix=torch.where(missing.any(1))[0]
            self.assertEqual(len(ix),12)
            self.assertTrue((ix.diff()==1).all() and ix.min()>0 and ix.max()<63)
            self.assertTrue((missing[ix].sum(1)==1+empty).all())
            for s in (0,1):
                for l,b in ((63*s,63),(126+42*s,42),(225+63*s,63),(222+s,1),(351+s,1)):
                    self.assertTrue((clip[:,l:l+b]==(~missing[:,s,None]).float()).all())
            self.assertTrue((clip[:,210:220]==1).all() and (clip[:,224]==1).all())

    def test_ineligible(self):
        for n in (2,10,60):
            x=torch.ones(n,353)
            x[:,221]=0
            self.assertIsNone(self.policy('RT1')(x,np.random.default_rng(1),(False,2)))
            self.assertIsNone(self.policy('RT2')(x,np.random.default_rng(2),(True,16)))

    def test_reproducible(self):
        for arm in ARMS:
            policy=self.policy(arm)
            for seed in range(12):
                x=torch.ones(64,353)
                y=x.clone()
                policy(x,np.random.default_rng(seed))
                policy(y,np.random.default_rng(seed))
                self.assertTrue(torch.equal(x,y))
                if arm in ('RT0','RT5'):
                    self.assertTrue((x==1).all())
