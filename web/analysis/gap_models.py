"""Compare out-of-signer predictions. Run after analysis.gap_study."""
import json
import joblib
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from analysis.gap_study import OUT, KEYS, LIMIT, LENGTHS, SEED

NAMES = ('V3','LR','CatBoost','MLP')


def models():
    return {
        'LR':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500)),
        'CatBoost':CatBoostClassifier(iterations=180,depth=5,learning_rate=.06,
            random_seed=SEED,thread_count=3,verbose=False,allow_writing_files=False),
        'MLP':make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),
            random_state=SEED, batch_size=256, max_iter=100, n_iter_no_change=8))}


def train(d):
    x = np.column_stack([d[k] for k in KEYS])
    y = d['error'] < LIMIT
    g = d['signer']
    fold = np.full(len(y), -1)
    scores = {k:np.zeros(len(y)) for k in NAMES[1:]}
    for i,(a,b) in enumerate(GroupKFold(5).split(x,y,g)):
        assert not set(g[a]).intersection(g[b])
        fold[b] = i
        for name, model in models().items():
            model.fit(x[a],y[a])
            scores[name][b] = model.predict_proba(x[b])[:,1]
        print(i,len(b),len(set(g[b])),flush=True)
    assert (fold>=0).all()
    np.savez_compressed(OUT/'scores.npz',fold=fold,**scores)
    for name, model in models().items():
        model.fit(x,y)
        joblib.dump(model, OUT/(name+'.joblib'))


def interval(samples):
    return [float(v) for v in [samples[0], *np.nanpercentile(samples[1:], [2.5,97.5])]]


def cluster_auc(y, score, group, weights):
    # Concordance counts by positive/negative signer pair. Half credit for ties.
    n = weights.shape[1]
    counts = np.zeros((n,n))
    for i in range(n):
        neg = np.sort(score[(group==i)&~y])
        pos = score[y]
        credit = (np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right'))/2
        counts[:,i] = np.bincount(group[y],credit,minlength=n)
    denom = (weights@np.bincount(group[y],minlength=n))*(weights@np.bincount(group[~y],minlength=n))
    auc = np.divide(((weights@counts)*weights).sum(1),denom,
                    out=np.full(len(weights),np.nan),where=denom>0)
    assert abs(auc[0]-roc_auc_score(y,score))<1e-8
    return auc


def report(d):
    d.update(dict(np.load(OUT/'scores.npz')))
    signers,g = np.unique(d['signer'],return_inverse=True)
    n = len(signers)
    w = np.vstack([np.ones(n),np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,2000)])
    result = dict(clips=len(set(d['uid'])),signers=n,rows=len(g),
                  max_share=float(np.bincount(g).max()/len(g)),gaps={})
    def stats(sel, full=False):
        group = g[sel]
        e = d['error'][sel]
        y = e < LIMIT
        denominator = w@np.bincount(group,minlength=n)
        def avg(values):
            return (w@np.bincount(group,values,minlength=n))/denominator
        row = dict(success=interval(avg(y)),error=interval(avg(e)))
        aucs = {}
        for k in NAMES:
            s = d[k][sel]
            aucs[k] = cluster_auc(y,s,group,w)
            take = np.argsort(-s,kind='stable')[:int(len(s)*.8)]
            row[k] = dict(auc=interval(aucs[k]),success80=float(y[take].mean()),
                          error80=float(e[take].mean()))
            if k!='V3':
                row[k]['brier'] = interval(avg((s-y)**2))
            if full:
                print(k,row[k],flush=True)
        for k in ('LR','MLP','V3'):
            row['CatBoost-'+k] = interval(aucs['CatBoost']-aucs[k])
        row['MLP-LR'] = interval(aucs['MLP']-aucs['LR'])
        return row
    counts = np.bincount(g)
    result["sensitivity"] = {k:dict(auc=float(roc_auc_score(d["error"] < LIMIT, s)),
        equal_signer_auc=float(roc_auc_score(d["error"] < LIMIT, s, sample_weight=1/counts[g])))
        for k,s in [(k,d[k]) for k in NAMES]+[("duration",-d["length"])]}
    result['all'] = stats(np.ones(len(g),bool),True)
    for mode in ('one','both'):
        group = d['mode']=='both'
        if mode=='one':
            group = ~group
        result['gaps'][mode] = {str(l):stats(group & (d['length']==l)) for l in LENGTHS}
    (OUT/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    data = dict(np.load(OUT/'samples.npz'))
    train(data)
    report(data)
