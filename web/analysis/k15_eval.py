"""Compare reconstruction, rejection and recognition on identical validation masks."""
import json
import numpy as np
import torch
from catboost import CatBoostClassifier,CatBoostRegressor
from analysis.k15 import D,BINS,load_models,predict,metrics,ci
from analysis.k15_recognition import K,encode,score,classifier


def infer(models,x,b):
    p,g,h=predict(models,x,b)
    def risk(k,x):
        return CatBoostClassifier().load_model(str(D/f'risk{k}.cbm')).predict_proba(x,thread_count=1)[:,1]
    use=CatBoostRegressor().load_model(str(D/'gate.cbm')).predict(g,thread_count=1)<0
    p['K6']=np.where(use[:,None,None,None],p['K4'],p['K1'])
    scores=dict(K1risk=risk(1,g),K7=np.where(use,risk(4,g),risk(1,g)),K8=risk(8,h),old=risk('old',g[:,:12]))
    p.update(K1risk=p['K1'],K7=p['K6'],K8=p['K1'],old=p['K1'])
    return p,scores


def stats(values,scores,ix,signer):
    out={}
    for key,v in values.items():
        chosen=ix & (scores[key]<=.1) if key in scores else ix
        out[key]=dict(n=int(chosen.sum()),avg=v[chosen].mean(0).tolist() if chosen.any() else None)
        if key in scores:
            order=np.flatnonzero(ix)[np.argsort(scores[key][ix],kind='stable')]
            out[key]['fixed']={str(c):v[order[:round(len(order)*c)]].mean(0).tolist() for c in (.25,.5,.75)}
        else:
            out[key]['delta']=ci(signer[ix],(v[ix,0]-values['K1'][ix,0])[:,None])[0]
    return out


@torch.no_grad()
def recognition(d,p,scores,groups,real=False):
    z=dict(np.load(K/'probe.npz'))
    v=z['val']
    ids={u:i for i,u in enumerate(z['uid'])}
    model=classifier()
    model.load_state_dict(torch.load(D/'classifier.pt',weights_only=True))
    model.eval()
    def evaluate(sums):
        x=encode(sums[v],z['counts'][v])
        pred=torch.cat([model(t) for t in x.split(256)]).argmax(1).numpy()
        return score(z['y'][v],pred)
    out={'original':evaluate(z['sums'])}
    for name,ix in groups.items():
        a=z['sums'].copy()
        if real:
            clips=z['clip']
            bins=z['bins']
        else:
            clips=np.array([ids[u] for u in d['uid']])
            bins=(d['start'][:,None]+np.arange(15))*8//d['frames'][:,None]
            assert len(set(clips[ix]))==ix.sum()
        assert v[clips].all()
        def update(buf,points,sel):
            for j in range(bins.shape[1]):
                take=sel&(d['length']>j)
                np.add.at(buf,(clips[take],bins[take,j],d['side'][take]),points[take,j])
        if not real:
            update(a,-d['target'],ix)
        results={'missing':evaluate(a),'clips':len(set(clips[ix]))}
        for key,q in p.items():
            restored=a.copy()
            update(restored,q,ix&(scores[key]<=.1) if key in scores else ix)
            results[key]=evaluate(restored)
        out[name]=results
    return out


def run():
    torch.set_num_threads(1)
    models=load_models()
    with np.load(D/'data.npz') as z:
        v=z['val']
        d={k:z[k][v] for k in z.files}
    n=d['length']
    p,scores=infer(models,d['features'],d['base'])
    values={k:metrics(q,d['target'],n) for k,q in p.items()}
    groups={f'{a}-{b}':(n>=a)&(n<=b) for a,b in BINS}
    groups['all']=n>0
    out={k:stats(values,scores,ix,d['signer']) for k,ix in groups.items()}
    out['lengths']={i:stats(values,scores,n==i,d['signer']) for i in range(1,16)}
    np.savez(D/'val_errors.npz',**values,**{'risk_'+k:v for k,v in scores.items()},length=n,signer=d['signer'])
    (D/'report.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    del groups['all']
    if (D/'classifier.pt').exists():
        rec=recognition(d,p,scores,groups)
        z=dict(np.load(K/'probe.npz'))
        # Match the zero padding used for the 15-step TCN during training.
        pad=lambda a:np.pad(a,[(0,0),(0,12)]+[(0,0)]*(a.ndim-2))
        p,scores=infer(models,pad(z['features']),pad(z['base']))
        rec.update(rec_real=recognition(z,p,scores,{'natural':z['length']>0},True))
        assert rec['original']==rec['rec_real']['original']
        (D/'recognition.json').write_text(json.dumps(rec,indent=2))


if __name__=='__main__':
    run()
