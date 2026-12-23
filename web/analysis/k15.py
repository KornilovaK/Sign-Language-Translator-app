"""Long-gap study with separate training, gating and validation people."""
import json
import numpy as np
import torch
from catboost import CatBoostClassifier,CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from analysis.k15_data import D,BINS
from analysis.kinematic import train_local,interpolate,anchors,constrain,residual,gate_features,norm,net
from analysis.k_eval import metrics
from analysis.recovery_strata import ci


def split(d):
    tr=np.flatnonzero(~d['val'])
    a,b=next(GroupKFold(4).split(tr,groups=d['signer'][tr]))
    parts=tr[a],tr[b],np.flatnonzero(d['val'])
    for i,ix in enumerate(parts):
        assert not set(d['signer'][ix])&set(d['signer'][np.concatenate(parts[:i]+parts[i+1:])])
    return parts


def fit(d,a):
    rng=np.random.default_rng(157)
    ix=rng.choice(a,min(16000,len(a)),replace=False)
    for k in [1,4,5]:
        m,mu,sd=train_local(d,ix,k,98+k)
        torch.save(m.state_dict(),D/f'{k}.pt')
        np.savez(D/f'{k}.npz',mu=mu,sd=sd)
        if k==1:
            x=d['features'][ix]
            valid=x[:,:,0]>0
            z=((x[valid]-mu)/sd).clip(-6,6)
            y=(d['target'][ix]-d['base'][ix])[valid].reshape(len(z),63)
            model=Ridge(alpha=1000).fit(z,y)
            np.savez(D/'ridge.npz',coef=model.coef_,bias=model.intercept_)
        print('trained',k,len(ix),flush=True)


def load_models():
    models={}
    for k in (1,4,5):
        m=net('tcn' if k==5 else 'mlp')
        m.load_state_dict(torch.load(D/f'{k}.pt',weights_only=True))
        z=np.load(D/f'{k}.npz')
        models[k]=m.eval(),z['mu'],z['sd']
    models['ridge']=dict(np.load(D/'ridge.npz'))
    return models


def predict(models,x,b):
    t=x[:,:,0,None,None]
    l,h=anchors(x)
    linear=l[:,None]*(1-t)+h[:,None]*t
    _,mu,sd=models[1]
    ridge=models['ridge']
    rr=(((x-mu)/sd).clip(-6,6)@ridge['coef'].T+ridge['bias']).reshape(b.shape)
    mlp=residual(models[1],x)
    p=b+(rr+mlp)*.5
    q,r=interpolate(x)
    local=q+residual(models[4],x)@r
    gate=gate_features(x,p,local)
    diff=norm(rr-mlp).mean(2)*(x[:,:,0]>0)
    risk=np.column_stack([gate[:,:15],diff.max(1),diff.sum(1)/x[:,0,1]])
    return dict(linear=linear,K0=b,K1=p,K2=q,K3=constrain(x,q),K4=local,
                K5=q+residual(models[5],x)@r),gate,risk


def calibrate(models,d,ix):
    rng=np.random.default_rng(159)
    ix=rng.choice(ix,min(9000,len(ix)),replace=False)
    p,g,h=predict(models,d['features'][ix],d['base'][ix])
    n=d['length'][ix]
    e=[norm(p[k]-d['target'][ix]).mean(2)*(np.arange(15)<n[:,None]) for k in ('K1','K4')]
    params=dict(depth=5,iterations=120,learning_rate=.07,random_seed=71,
                thread_count=1,verbose=False,allow_writing_files=False)
    gate=CatBoostRegressor(**params).fit(g,(e[1]-e[0]).sum(1)/n)
    gate.save_model(str(D/'gate.cbm'))
    for key,x,y in [('1',g,e[0]),('4',g,e[1]),('8',h,e[0]),('old',g[:,:12],e[0])]:
        risk=CatBoostClassifier(**params).fit(x,(y.max(1)>10).astype(int))
        risk.save_model(str(D/f'risk{key}.cbm'))
    print('gate',len(ix),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    d=dict(np.load(D/'data.npz'))
    a,b,c=split(d)
    print(len(a),len(b),len(c),flush=True)
    fit(d,a)
    calibrate(load_models(),d,b)


class K8:
    """K1 plus selective risk without computing any K4 predictions."""
    def __init__(self):
        self.net=net('mlp')
        self.net.load_state_dict(torch.load(D/'1.pt',weights_only=True))
        self.net.eval()
        z=dict(np.load(D/'1.npz'))
        self.pack=self.net,z['mu'],z['sd']
        self.ridge=dict(np.load(D/'ridge.npz'))
        self.risk=CatBoostClassifier().load_model(str(D/'risk8.cbm'))

    def __call__(self,x,b,threshold=.1):
        from analysis.palm_motion import decompose
        if x.shape[1:]!=(15,265) or not np.all((x[:,:,0]>0).sum(1)==x[:,0,1]):
            raise ValueError('Expected padded features and consistent lengths')
        _,mu,sd=self.pack
        rr=(((x-mu)/sd).clip(-6,6)@self.ridge['coef'].T+self.ridge['bias']).reshape(b.shape)
        mlp=residual(self.pack,x)
        diff=norm(rr-mlp).mean(2)*(x[:,:,0]>0)
        a,c=anchors(x)
        h=np.column_stack([x[:,0,1:13],*decompose(a.astype(float),c.astype(float)),
                           diff.max(1),diff.sum(1)/x[:,0,1]])
        risk=self.risk.predict_proba(h,thread_count=1)[:,1]
        valid=(x[:,:,0]>0)&(risk[:,None]<=threshold)
        return np.where(valid[...,None,None],b+.5*(rr+mlp),0),risk,valid
