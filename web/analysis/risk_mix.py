"""Group-held-out Recovery Risk and transfer from old distortions to new ones."""
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from analysis.recovery_mix import METHODS,KINDS,DEST,MODES,FEATURES,fit,bootstrap


def summarize(y,p):
    assert np.isfinite(p).all()
    select = p<=.1
    return dict(n=len(y),failures=int(y.sum()),auc=roc_auc_score(y,p) if len(np.unique(y))==2 else None,
                ap=average_precision_score(y,p),brier=brier_score_loss(y,p),mean=float(p.mean()),
                accepted=int(select.sum()),failed=int(y[select].sum()))


def run():
    keys = ['uid','signer','kind','mode','start','side','length','x','e']
    with np.load(DEST/'synthetic.npz') as a,np.load(DEST/'damaged.npz') as b:
        uid,s,kind,mode,start,side,length,x,e = [np.concatenate([a[k],b[k]]) for k in keys]
    assert np.isfinite(x).all() and np.isfinite(e).all()
    report = dict(features=FEATURES,methods={},risk={})
    video = kind=='video'
    extra = video & ~np.isin(mode,MODES)
    y = e[:,-1,1]>10
    for name in KINDS:
        mask = kind==name
        ci = bootstrap(s[mask])
        report['methods'][name] = {method:dict(mpjpe=ci(e[mask,i,0]),tips=ci(e[mask,i,2]),
            failure=ci(e[mask,i,1]>10),delta_linear=ci(e[mask,i,0]-e[mask,0,0]),
            by_length=[float(e[mask & (length==n),i,0].mean()) if (mask & (length==n)).any()
                       else None for n in [1,2,3]]) for i,method in enumerate(METHODS)}
    unique = np.unique(np.column_stack([uid,start.astype(str),side.astype(str),length.astype(str)]),
                       axis=0,return_index=True)[1]
    first = np.zeros(len(y),bool)
    first[unique] = True
    folds = list(GroupKFold(5).split(x,groups=s))
    all_scores = {}
    for name,mask in [('random',kind=='random'),('random_model',~video),
                      ('all',np.ones(len(y),bool)),('transfer',~extra)]:
        scores = np.full(len(y),np.nan)
        for a,b in folds:
            assert not set(s[a]) & set(s[b])
            train = a[mask[a] & first[a]]
            model = fit(x[train],y[train].astype(int))
            scores[b] = model.predict_proba(x[b],thread_count=2)[:,1]
        item = dict(train_unique=int((mask & first).sum()))
        for group,ix in [('random',kind=='random'),('model',kind=='model'),('video',video),('extra',extra)]:
            item[group] = summarize(y[ix],scores[ix])
        tr = mask & first
        fit(x[tr],y[tr].astype(int)).save_model(str(DEST/f'risk_{name}.cbm'))
        report['risk'][name] = item
        all_scores[name] = scores
        print(name,item['video'],item['extra'],flush=True)
    report['paired_brier'] = {}
    for key,ix in [('video',video),('extra',extra)]:
        ci = bootstrap(s[ix])
        for m in ['random_model','all','transfer']:
            report['paired_brier'][key+'_'+m] = ci((all_scores[m][ix]-y[ix])**2-(all_scores['random'][ix]-y[ix])**2)
    report['video_signers'] = len(np.unique(s[video]))
    report['video_clips'] = len(np.unique(uid[video]))
    np.savez_compressed(DEST/'predictions.npz',**all_scores)
    (DEST/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
