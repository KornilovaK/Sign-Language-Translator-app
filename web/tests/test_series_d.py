import unittest
import numpy as np
import torch
from training.series_d import render,WorldInput


class SeriesDTest(unittest.TestCase):
    def setUp(self):
        self.mean = np.arange(220,dtype=float)/100
        self.std = np.arange(220,dtype=float)/200+1
        self.x = np.ones((3,225),dtype=np.float32)
        self.world = np.arange(378,dtype=np.float32).reshape(3,126)/100
        self.flags = np.array([[1,2,0,0,1],[2,1,1,0,0],[1,1,0,0,0]],dtype=np.uint8)

    def variant(self,name):
        return render(name,self.x*2,self.x,self.world,self.flags,self.mean,self.std)

    def test_masks(self):
        self.assertFalse(self.variant('D0')[:,225:].any())
        self.assertFalse(self.variant('D1')[0,63:126].any())
        self.assertFalse(self.variant('D1')[0,168:210].any())
        self.assertFalse(self.variant('D2')[:,225:].any())
        np.testing.assert_equal(self.variant('D3')[:,-2:],1)
        np.testing.assert_equal(self.variant('D4')[:,-2:],[[1,0],[1,1],[1,1]])
        np.testing.assert_equal(self.variant('D6')[:,-2:],[[1,0],[0,1],[1,1]])

    def test_swap(self):
        a,b = self.variant('D4'),self.variant('D5')
        np.testing.assert_equal(a[1:],b[1:])
        np.testing.assert_equal(b[0,-2:],[0,1])
        np.testing.assert_equal(b[0,288:351],a[0,225:288])
        np.testing.assert_allclose(b[0,:63]*self.std[:63]+self.mean[:63],
                                   a[0,63:126]*self.std[63:126]+self.mean[63:126],rtol=1e-6)

    def test_world_branch(self):
        model = WorldInput(torch.nn.Linear(225,128))
        a = torch.from_numpy(self.variant('D3'))
        torch.testing.assert_close(model(a),model.image(a[:,:225]))
        model(a).sum().backward()
        self.assertGreater(model.world.weight.grad.abs().sum().item(),0)
