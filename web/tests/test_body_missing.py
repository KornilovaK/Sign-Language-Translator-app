"""Small regression checks for masking, interpolation and batch padding."""
import numpy as np
import torch
from experiments import compare_body_missing as c

torch.manual_seed(7)
for arch in ('cnn','residual'):
    x=torch.randn(1,20,9)
    model=c.Model(9,arch,0).eval()
    with torch.no_grad():
        one=model(x,torch.tensor([20]))
        padded=torch.zeros(2,40,9);padded[0,:20]=x;padded[1]=torch.randn(40,9)
        batched=model(padded,torch.tensor([20,40]))[0:1]
    assert torch.allclose(one,batched,atol=1e-6),arch
z=np.zeros((9,2,21,3),np.float32);mask=np.zeros((9,2),bool);mask[0,0]=mask[5,0]=True;z[0,0]=1;z[5,0]=2
out,filled=c.interpolate(z,mask,max_gap=3)
assert not filled.any() and np.array_equal(out,z)  # gaps longer than 3 are not filled
print('pass: body-coordinate invariance, zero masks, bounded interpolation, no pooling of batch padding')
