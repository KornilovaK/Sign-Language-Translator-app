"""Evaluate frozen signer-held-out models, keeping complete ties for risk curves."""
import json
import numpy as np
import torch
from catboost import CatBoostClassifier
from analysis.selective_xyz import ROOT,DIR,CACHE,NAMES,net


def evaluate(d,folds,*,return_pair=False):
    torch.set_num_threads(1)
    x,base,target,n = [d[k] for k in ('features','base','target','length')]
    valid = np.arange(3)<n[:,None]
    pred = {name:np.full_like(base,np.nan) for name in NAMES}
    score = {name:np.full(len(x),np.nan) for name in NAMES}
    for i in np.unique(folds):
        ix = folds==i
        pred['adaptive'][ix] = base[ix]
        with np.load(ROOT/f'fold{i}.npz') as z:
            inp = np.clip((x[ix]-z['mean'])/z['std'],-6,6)*valid[ix,...,None]
            pred['ridge'][ix] = base[ix]+(inp@z['coef'].T+z['bias']).reshape(base[ix].shape)
        for name in ('mlp','tcn'):
            model = net(name)
            model.load_state_dict(torch.load(ROOT/f'{name}{i}.pt',weights_only=True,map_location='cpu'))
            with torch.no_grad():
                r = model.eval()(torch.from_numpy(inp).transpose(1,2)).transpose(1,2).numpy()
            pred[name][ix] = base[ix]+r.reshape(base[ix].shape)
        pred['blend'][ix] = (pred['ridge'][ix]+pred['mlp'][ix])/2
        for name in NAMES:
            gate = CatBoostClassifier()
            gate.load_model(str(DIR/f'{name}{i}.cbm'))
            score[name][ix] = gate.predict_proba(x[ix,0,1:13],thread_count=1)[:,1]
    if return_pair:
        return pred["ridge"],pred["mlp"]
    errors = {}
    for name,p in pred.items():
        errors[name] = np.linalg.norm(p-target,axis=-1).mean(-1)*valid
        assert np.isfinite(errors[name]).all() and np.isfinite(score[name]).all()
    return errors,score


def report(d,folds,tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    err,score = evaluate(d,folds)
    if tag=='pilot':
        with np.load(ROOT/'oof.npz') as z:
            for k in NAMES[:-1]:
                assert np.allclose(err[k],np.linalg.norm(z[k]-d['target'],axis=-1).mean(-1),atol=.001)
    groups = ['random','model','video'] if tag=='pilot' else ['video']
    fig,axes = plt.subplots(1,len(groups),figsize=(5*len(groups)+1,4.7),squeeze=False)
    out = {}
    for ax,g in zip(axes[0],groups):
        ix = d['kind']==g
        total = int(ix.sum())
        out[g] = {}
        for name,color in zip(NAMES,['#555966','#1265ad','#d95925','#01836a','#8e45af']):
            p = score[name][ix]
            bad = err[name][ix].max(1)>10
            mp = err[name][ix].sum(1)/d['length'][ix]
            order = np.argsort(p)
            end = np.r_[np.diff(p[order])!=0,True]
            num = np.arange(1,total+1)[end]
            risk = np.cumsum(bad[order])[end]/num
            cov = num/total
            ax.plot(cov*100,risk*100,color=color,lw=1.6,label=name)
            sel = p<=.1
            if sel.any():
                ax.scatter(sel.mean()*100,bad[sel].mean()*100,s=24,color=color,edgecolor='white',linewidth=.5,zorder=5)
            out[g][name] = dict(total=total,mpjpe=float(mp.mean()),failures=int(bad.sum()),
                accepted=int(sel.sum()),failed=int(bad[sel].sum()),brier=float(np.mean((bad-p)**2)),
                aurc=float(np.diff(np.r_[0,cov])@risk),
                risk_at={str(k):float(risk[np.searchsorted(cov,k/100)]) for k in (50,60,70,80,90)})
        ax.set_title(dict(random='Случайные',model='По модели потери',video=f'Повреждение видео · {total}')[g])
        ax.set(xlim=(0,100),ylim=(0,None),xlabel='Принято интервалов, %')
        ax.grid(alpha=.2)
    axes[0,0].set_ylabel('Доля крупных ошибок среди принятых, %')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=5,fontsize=9)
    fig.suptitle('Риск восстановления кисти   /   точки — порог 0,10',fontsize=13)
    fig.tight_layout(rect=(0,.07,1,.98))
    fig.savefig(DIR/f'{tag}.png',dpi=155)
    plt.close(fig)
    (DIR/f'{tag}.json').write_text(json.dumps(out,indent=2))
    np.savez(DIR/f'{tag}.npz',folds=folds,**score,**{'err_'+k:v for k,v in err.items()})


if __name__=='__main__':
    with np.load(CACHE) as z, np.load(ROOT/'oof.npz') as o:
        report(dict(z),o['folds'],'pilot')
