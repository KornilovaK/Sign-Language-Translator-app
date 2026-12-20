"""Checks for clip-coherent augmentation, masks and no semantic flipping."""
import numpy as np
from preprocessing.full_slovo_features import build_features,coherent_augment,standardize,NUM_CONT

n=15;h=np.zeros((n,2,21,3),np.float32);p=np.zeros((n,33,3),np.float32);m=np.ones((n,3),bool)
p[:,11,:2]=(.35,.45);p[:,12,:2]=(.65,.45);p[:,0,:2]=(.5,.2);p[:,13,:2]=(.3,.6);p[:,14,:2]=(.7,.6)
for t in range(n):
 h[t,0,:,0]=.37+.002*t;h[t,0,:,1]=.36;h[t,1,:,0]=.62-.002*t;h[t,1,:,1]=.39
m[3,:2]=False;h[3]=0
class Always:
 def __init__(self):self.q=iter([0.,1.03,.02,-.01,1.])
 def random(self):return next(self.q)
 def uniform(self,a,b):return next(self.q)
a,b,c,info=coherent_augment(h,p,m,Always());assert info['affine_applied'] and info['speed']==1
assert np.array_equal(c,m) and np.all(a[3]==0)
assert np.allclose(a[m[:,:2],:,:2],(h[m[:,:2],:,:2]-.5)*1.03+[.52,.49],atol=1e-6)
x,v=build_features(h,p,m,640,480);y,v2=build_features(a,b,c,640,480)
assert np.array_equal(v,v2) and np.allclose(x[:,126:220],y[:,126:220],atol=2e-6)
assert np.allclose(x[3,:210],0) and np.array_equal(x[:,-5:],y[:,-5:])
z=standardize(x,v,np.ones(NUM_CONT,np.float32),np.ones(NUM_CONT,np.float32));assert np.all(z[:,:NUM_CONT][~v]==0)
class Slow:
 def __init__(self):self.q=iter([1.,0.,.9])
 def random(self):return next(self.q)
 def uniform(self,a,b):return next(self.q)
h2,p2,m2,info=coherent_augment(h,p,m,Slow());assert len(h2)>len(h) and info['speed']==.9
assert np.array_equal(h2[0],h[0]) and np.array_equal(h2[-1],h[-1]) and all(any(np.array_equal(f,x) for x in h) for f in h2)
print('pass: clip-wide affine, translation/scale cancellation, masks, monotone clip-wide speed; no flip')
