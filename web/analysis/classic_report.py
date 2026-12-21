"""Whole-gap selective risk and matched-window comparisons on out-of-fold scores."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from analysis.classic_gate import OUT, ROOT, DEST, NAMES, LIMIT, THRESHOLDS, SEED


def take(a,idx):
    return a[np.arange(len(idx)),idx]


def metrics(signers,err,bad,risk,choice):
    ids,g=np.unique(signers,return_inverse=True)
    n=len(ids)
    weights=np.vstack([np.ones(n),np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,2000)])
    def total(v):
        return weights@np.bincount(g,weights=v,minlength=n)
    def ci(x):
        if not np.isfinite(x[0]):
            return None
        return [float(x[0]),*np.nanpercentile(x[1:],[2.5,97.5]).tolist()]
    def ratio(num,den):
        return ci(np.divide(num,den,out=np.full_like(den,np.nan),where=den>0))
    def summary(mask,valid):
        use=mask&valid
        count=total(use)
        return dict(n=int(use.sum()),coverage=ratio(count,total(valid)),
                    error=ratio(total(err*use),count),failure=ratio(total(bad&use),count))
    length=np.tile(np.repeat([1,3,5,7,9],3),len(g)//15)
    valid=np.ones_like(bad)
    return dict(scenarios=len(g),signers=n,auc=roc_auc_score(bad,risk),
        brier=float(np.mean((risk-bad)**2)),choices=dict(zip(NAMES,np.bincount(choice,minlength=7).tolist())),
        thresholds={str(t):summary(risk<=t,valid) for t in THRESHOLDS},
        gaps={str(l):{str(t):summary(risk<=t,length==l) for t in (.05,.1,.2,1.)} for l in np.unique(length)})


def run():
    signers=np.load(ROOT/'windows.npz')['signer']
    data={}
    report={}
    for size in (21,11):
        d=dict(np.load(OUT/f'oof-{size}.npz'))
        i=d['choice']
        val=(take(d['mean'],i),take(d['peak'],i)>=LIMIT,d['risk'],i)
        data[size]=val
        report[str(size)]=metrics(signers[d['keep']].repeat(15),*val)
        if size==21:
            common=d['keep']
            if not (OUT/'oof-11.npz').exists():
                return report
    from analysis.adaptive_report import bootstrap
    match=common.repeat(15)
    before=tuple(v[match] for v in data[11])
    report['11_matched']=metrics(signers[common].repeat(15),*before)
    ci=bootstrap(signers[common])
    report['change21']=dict(error=ci(data[21][0]-before[0]),
                            failure=ci(data[21][1].astype(float)-before[1]))
    matched=dict(np.load(OUT/'matched-11.npz'))
    np.testing.assert_array_equal(matched['keep'],common)
    idx=matched['choice']
    comparable=(take(matched['mean'],idx),take(matched['peak'],idx)>=LIMIT,matched['risk'],idx)
    report['same_train11']=metrics(signers[common].repeat(15),*comparable)
    report['same_train_delta']=dict(error=ci(data[21][0]-comparable[0]),
                            failure=ci(data[21][1].astype(float)-comparable[1]))
    mixed=[]
    for one,two in zip(data[11],data[21]):
        v=one.copy()
        v[match]=two
        mixed.append(v)
    report['fallback']=metrics(signers.repeat(15),*mixed)
    prev=np.load(DEST/'scores.npy').argmin(-1).ravel()
    networks=np.stack([np.nanmean(np.load(ROOT/f'{name}-errors.npy'),3).ravel()
                       for name in ('BiGRU','TCN','Graph')],1)
    old=take(np.column_stack([d['mean'],networks]),prev)
    ci=bootstrap(signers)
    report['delta_vs_previous']={key:ci(values-old) for key,values in (
        ('11',data[11][0]),('fallback',mixed[0]))}
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    return report


if __name__=='__main__':
    for k,v in run().items():
        if 'thresholds' in v:
            print(k,v['auc'],v['thresholds']['1.0'],v['thresholds']['0.05'])
        else:
            print(k,v)
