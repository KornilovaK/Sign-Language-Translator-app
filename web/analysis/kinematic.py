"""Short-gap reconstruction in millimetres. Row-vector SO(3) convention."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from catboost import CatBoostRegressor,CatBoostClassifier
from analysis.k_probe import K
from analysis.selective_xyz import net,inner,ROOT,CACHE
from analysis.palm_motion import decompose

P=[0,5,9,13,17]
PAR=np.array([0 if i%4==1 else i-1 for i in range(1,21)])
norm=lambda v:np.linalg.norm(v,axis=-1)


def anchors(x):
    return x[:,0,13:139].reshape(-1,2,21,3).transpose(1,0,2,3)


def rotation(a,b):
    def palm(x):
        y=x[:,P].astype(float)
        return y-y.mean(1,keepdims=True)
    u,_,vt=np.linalg.svd(palm(a).transpose(0,2,1)@palm(b))
    u[:,:,-1]*=np.sign(np.linalg.det(u@vt))[:,None]
    return u@vt


def interpolate(x):
    a,b=anchors(x)
    r=rotation(a,b)
    t=x[:,:,0,None,None]
    v=Rotation.from_matrix(r).as_rotvec()
    rt=Rotation.from_rotvec((v[:,None]*t[...,0]).reshape(-1,3)).as_matrix().reshape(len(x),x.shape[1],3,3)
    ca,cb=[p[:,P].mean(1,keepdims=True) for p in (a,b)]
    local=(1-t)*(a-ca)[:,None]+t*((b-cb)@r.transpose(0,2,1))[:,None]
    return (local@rt+(1-t)*ca[:,None]+t*cb[:,None]).astype('f'),rt.astype('f')


def bones(x):
    return x[...,1:,:]-x[...,PAR,:]


def constrain(x,q):
    lengths=sum(norm(bones(p)) for p in anchors(x))*.5
    v=bones(q)
    v*= (lengths[:,None]/norm(v).clip(1e-8))[...,None]
    return np.concatenate([q[:,:,:1],q[:,:,:1]+v.reshape(len(x),x.shape[1],5,4,3).cumsum(3).reshape(v.shape)],2)


def train_local(d,idx,k,seed):
    torch.manual_seed(seed)
    x=d['features'][idx]
    q,r=interpolate(x)
    if k==1:
        q,r=d["base"][idx],np.eye(3,dtype="f")
    mask=x[:,:,0]>0
    obs=x[mask]
    mu,sd=obs.mean(0),obs.std(0).clip(1e-6)
    z=torch.from_numpy(np.clip((x-mu)/sd,-6,6)*mask[...,None])
    y=torch.from_numpy(((d['target'][idx]-q)@r.swapaxes(-1,-2)).reshape(len(x),x.shape[1],63))
    model=net('mlp' if k in (1,4) else 'tcn')
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    rng=np.random.default_rng(seed)
    for _ in range(12):
        for j in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/256))):
            opt.zero_grad()
            pred=model(z[j].transpose(1,2)).transpose(1,2)
            loss=torch.nn.functional.smooth_l1_loss(pred[mask[j]],y[j][mask[j]],beta=2.)
            loss.backward()
            opt.step()
    return model.eval(),mu,sd


@torch.no_grad()
def residual(pack,x):
    model,mu,sd=pack
    z=np.clip((x-mu)/sd,-6,6)*(x[:,:,0:1]>0)
    return model(torch.from_numpy(z).transpose(1,2)).transpose(1,2).numpy().reshape(len(x),x.shape[1],21,3)


def gate_features(x,p,q):
    a,b=anchors(x)
    dist=norm(p-q).mean(2)*(x[:,:,0]>0)
    return np.column_stack([x[:,0,1:13],*decompose(a.astype(float),b.astype(float)),dist.max(1),
                            dist.sum(1)/x[:,0,1]])


def train():
    torch.set_num_threads(1)
    d=dict(np.load(CACHE))
    o=np.load(ROOT/'oof.npz')
    f=o['folds']
    for i in range(5):
        a=np.flatnonzero(o['keep']&(f!=i))
        for k in (4,5):
            m,mu,sd=train_local(d,a,k,42+i)
            torch.save(m.state_dict(),K/f'k{k}_{i}.pt')
            np.savez(K/f'k{k}_{i}.npz',mu=mu,sd=sd)
        # Two inner signer folds. No outer signer enters the gate training data.
        rows=[]
        for j in [(i+1)%5,(i+2)%5]:
            tr,va=a[f[a]!=j],a[f[a]==j]
            p=sum(inner(d,tr,va,700+i*5+j,pair_only=True))/2
            x=d['features'][va]
            q,r=interpolate(x)
            q+=residual(train_local(d,tr,4,900+i*5+j),x)@r
            errors=[norm(v-d['target'][va]).mean(2)*(x[:,:,0]>0) for v in (p,q)]
            rows.append((gate_features(x,p,q),*errors))
        X,e1,e4=map(np.concatenate,zip(*rows))
        params=dict(iterations=80,depth=4,learning_rate=.08,thread_count=1,verbose=False,
                    random_seed=42,allow_writing_files=False)
        gate=CatBoostRegressor(**params).fit(X,(e4-e1).sum(1)/X[:,0])
        gate.save_model(str(K/f'gate{i}.cbm'))
        # Predict separate failure probabilities before selection.
        for k,e in [(1,e1),(4,e4)]:
            risk=CatBoostClassifier(**params).fit(X,(e.max(1)>10).astype(int))
            risk.save_model(str(K/f'risk{k}_{i}.cbm'))
        print(i,len(a),len(X),flush=True)


if __name__=='__main__':
    train()


class Inference:
    def __init__(self,i):
        self.models={}
        for k in (1,4,5):
            root,stem=(ROOT,f'mlp{i}') if k==1 else (K,f'k{k}_{i}')
            model=net('tcn' if k==5 else 'mlp')
            model.load_state_dict(torch.load(root/f'{stem}.pt',weights_only=True,map_location='cpu'))
            if k==1:
                z=dict(np.load(ROOT/f'fold{i}.npz'))
                self.ridge=z
                self.models[k]=model.eval(),z['mean'],z['std']
            else:
                z=dict(np.load(K/f'{stem}.npz'))
                self.models[k]=model.eval(),z['mu'],z['sd']
        self.gate=CatBoostRegressor().load_model(str(K/f'gate{i}.cbm'))
        self.risks=[CatBoostClassifier().load_model(str(K/f'risk{k}_{i}.cbm')) for k in (1,4)]

    def __call__(self,k,x,base):
        if k==0:
            return base
        if k in (1,6,7):
            z=self.ridge
            ridge=(np.clip((x-z['mean'])/z['std'],-6,6)@z['coef'].T+z['bias']).reshape(base.shape)
            p=base+.5*(ridge+residual(self.models[1],x))
            if k==1:
                return p
        q,r=interpolate(x)
        if k==2:
            return q
        if k==3:
            return constrain(x,q)
        q+=residual(self.models[5 if k==5 else 4],x)@r
        if k in (4,5):
            return q
        if k not in (6,7):
            raise ValueError(k)
        g=gate_features(x,p,q)
        use=self.gate.predict(g,thread_count=1)<0
        selected=np.where(use[:,None,None,None],q,p)
        if k==6:
            return selected
        risks=[m.predict_proba(g,thread_count=1)[:,1] for m in self.risks]
        return selected,np.where(use,risks[1],risks[0]),use
