"""Audit E on validation only. Inputs: E.zip and optional e_replay output."""
from pathlib import Path
import sys,zipfile,json,hashlib
from collections import Counter
import numpy as np
from preprocessing.slovo_data import DATA

def run(path):
    z=zipfile.ZipFile(path)
    assert z.testzip() is None
    read=lambda f:json.loads(z.read('E/'+f))
    summary=read('summary.json')
    root=DATA/'series-d'
    raw=(root/'config.json').read_bytes()
    labels=json.loads(raw)['labels']
    rows=json.loads((root/'val.json').read_bytes())
    y=np.array([r['target'] for r in rows])
    ids=[r['video_id'] for r in rows]
    people,group=np.unique([r['signer'] for r in rows],return_inverse=True)
    bg=labels.index('no_event')
    counts=lambda a,w=None:np.bincount(a,weights=w,minlength=len(labels))
    def f1(p,w):
        return 2*counts(y,w*(y==p))/np.maximum(1e-15,counts(y,w)+counts(p,w))
    one=np.ones(len(y))
    info,curves,preds={}, {},{}
    for key,item in summary.items():
        folder=item['path']+'/'
        cfg=read(folder+'settings.json')
        assert cfg['model']==key and not cfg['smoke'] and cfg['seed']==20261220
        assert item['digest']==hashlib.sha256(raw+b'D6').hexdigest()
        assert read(folder+'completed.json')['best_epoch']==item['best_epoch']
        h=[json.loads(l) for l in z.read('E/'+folder+'history.jsonl').splitlines()]
        assert len(h)==item['epochs_run'] and max(h,key=lambda t:t['val']['macro_f1'])['epoch']==item['best_epoch']
        curves[key]=h
        v=read(folder+'best_val.json')['predictions']
        assert ids==[r['video_id'] for r in v] and np.array_equal(y,[r['target'] for r in v])
        p=preds[key]=np.array([r['prediction'] for r in v])
        best=item['best_val']
        assert np.allclose([f1(p,one).mean(),(y==p).mean(),np.mean([r['top5'] for r in v])],
                           [best[k] for k in ['macro_f1','top1','top5']])
        info[key]=dict(metrics=best,epoch=item['best_epoch'],minutes=sum(r['val']['epoch_seconds'] for r in h)/60,
                       params=read(folder+'environment.json')['parameters'],train=h[item['best_epoch']-1]['train']['macro_f1'],
                       false=int(((y==bg)&(p!=bg)).sum()),missed=int(((y!=bg)&(p==bg)).sum()))
    logits=DATA/'E_logits.npz'
    if logits.exists():
        data=np.load(logits)
        assert ids==data['ids'].tolist()
        x=data['logits']
        for i in range(3):
            print('CPU differences',i,int((x[i].argmax(1)!=preds[f'E{i}']).sum()))
        for name in ['12','02','01','012']:
            a=x[list(map(int,name))].mean(0)
            preds[name]=a.argmax(1)
            info[name]=dict(f1=float(f1(preds[name],one).mean()),acc=float((preds[name]==y).mean()),
                            top5=float((np.argpartition(a,-5)[:,-5:]==y[:,None]).any(1).mean()))
    p=preds['E2']
    right=p==y
    pairs={}
    # Positive cluster multiplier weights avoid dropping rare labels in the macro average.
    rng=np.random.default_rng(921)
    keys=['E0','E1','E2','E4']+[k for k in ('12','012') if k in preds]
    draws=np.array([[f1(preds[k],w[group]).mean() for k in keys]
                    for w in rng.exponential(size=(3000,len(people)))])
    for j,k in enumerate(keys):
        ok=preds[k]==y
        pairs[k]=dict(delta=100*(f1(preds[k],one)-f1(p,one)).mean(),
                      bounds=np.percentile(100*(draws[:,j]-draws[:,2]),[2.5,97.5]).tolist(),
                      wins=int((ok&~right).sum()),losses=int((~ok&right).sum()))
    def sub(ix):
        return [int(ix.sum()),*[round(100*float((preds[k][ix]==y[ix]).mean()),2) for k in keys]]
    offset=np.load(root/'val_offsets.npy')
    flags=np.load(root/'val_flags.npy',mmap_mode='r')
    affected=np.logical_or.reduceat((flags[:,:2]==2).any(1),offset[:-1])
    swaps=np.logical_or.reduceat(flags[:,4].astype(bool),offset[:-1])
    groups=json.loads(Path('training/logos_groups.json').read_bytes())['group']
    g=np.array(groups)
    within=(g[p]>=0)&(g[p]==g[y])&~right
    confusion=Counter((labels[a],labels[b]) for a,b in zip(y[~right],p[~right]))
    classes={label:sub(y==i) for i,label in enumerate(labels)}
    signers={s[:8]:sub(group==i) for i,s in enumerate(people)}
    subsets={'repairs':sub(affected),'other':sub(~affected),'swaps':sub(swaps),'stable':sub(~swaps)}
    out=dict(info=info,keys=keys,pairs=pairs,subsets=subsets,classes=classes,signers=signers,
             confusions=confusion.most_common(),same_group=int(within.sum()),wrong=int((~right).sum()),
             consensus_wrong=int((~np.stack([y==preds[k] for k in summary]).any(0)).sum()))
    (DATA/'E_analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
    for ax,(part,col,title) in zip(axes,[('val','macro_f1','Валидация · Macro F1, %'),('train','macro_f1','Обучение · Macro F1, %'),('val','loss','Валидация · Cross-entropy')]):
        for k,h in curves.items():
            vals=[r[part][col]*(100 if col!='loss' else 1) for r in h]
            ax.plot(np.arange(1,len(h)+1),vals,label=k,lw=2.6 if k=='E2' else 1.3)
        ax.set(title=title,xlabel='Эпоха')
        ax.grid(alpha=.2)
    axes[0].legend(ncol=2,fontsize=8)
    fig.savefig(DATA/'E_curves.png',dpi=145)

if __name__=='__main__':
    run(sys.argv[1])
