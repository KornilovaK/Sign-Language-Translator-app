"""Paired cluster bootstrap for replayed masks on clean anchors. No fitting."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'data/slovo-full-study/paired-v1'
V = ROOT/'loss-v3'
R = ROOT/'learn-xyz-v1/selective'
METHODS = ['adaptive','ridge','mlp','tcn','blend']


def ci(labels,values):
    labels,ix = np.unique(labels,return_inverse=True)
    m = len(labels)
    weights = np.random.default_rng(581).multinomial(m,np.ones(m)/m,10000)
    sums = np.zeros((m,values.shape[1]))
    np.add.at(sums,ix,values)
    draws = (weights@sums)/(weights@np.bincount(ix))[:,None]
    bounds = np.percentile(draws,[2.5,97.5],axis=0)
    return np.column_stack((values.mean(0),bounds.T)).tolist()


def compute(tag):
    with np.load(V/f'{tag}.npz') as d,np.load(R/f'{tag}.npz') as p:
        signer,uid,length,mode = [d[k] for k in ('signer','uid','length','mode')]
        e = np.stack([p['err_'+k] for k in METHODS],axis=2)
        check = np.linalg.norm(d['base']-d['target'],axis=-1).mean(-1)
        np.testing.assert_allclose(check,e[:,:,0],atol=.001)
        assert np.isfinite(e).all() and (e[np.arange(3)>=length[:,None]]==0).all()
    mean = e.sum(1)/length[:,None]
    fail = (e.max(1)>10).astype(float)*100
    values = np.column_stack([mean,mean-mean[:,0:1],fail,fail-fail[:,:1],100*(e>10).sum(1)/length[:,None],mean[:,4]-mean[:,2]])
    def group(sel,individual=False):
        unit = uid if individual else signer
        a = ci(unit[sel],values[sel])
        result = dict(n=int(sel.sum()),clips=len(set(uid[sel])),ids=len(set(signer[sel])),
                      blend_minus_mlp=a[-1],lengths=np.bincount(length[sel],minlength=4)[1:].tolist())
        for i,k in enumerate(METHODS):
            result[k] = dict(mm=a[i],delta=a[i+5],failure_pct=a[i+10],delta_pp=a[i+15],frame_error_pct=a[i+20])
        return result
    res = dict(counts=json.loads((V/f'{tag}.json').read_bytes()),overall=group(length>0))
    assert res['counts']['accepted']==len(length)
    for key,arr in [('mode',mode),('length',length),('signer',signer)]:
        table = res[key] = {}
        for val in np.unique(arr):
            sel = arr==val
            label = str(val)[:8] if key=='signer' else str(val)
            assert label not in table
            table[label] = group(sel,key=='signer')
            if key=='signer' and table[label]['clips']<2:
                for k in METHODS:
                    for v in table[label][k].values():
                        v[1:] = [None,None]
                table[label]['blend_minus_mlp'][1:] = [None,None]
    leave = np.array([mean[signer!=s].mean(0) for s in np.unique(signer)])
    delta = leave-leave[:,0:1]
    res['leave_one_out_delta'] = dict(zip(METHODS,np.stack([delta.min(0),delta.max(0)],1).tolist()))
    # Compare strata by signer only, without controlling for other factors by within-ID contrasts.
    for key,arr,ref in [('length',length,1),('mode',mode,'blur')]:
        out = res[key+'_paired'] = {}
        for val in np.unique(arr):
            if val==ref:
                continue
            diffs = []
            for s in np.unique(signer):
                a,b = (signer==s)&(arr==ref),(signer==s)&(arr==val)
                if min(len(set(uid[a])),len(set(uid[b])))>=5:
                    diffs.append(mean[b].mean(0)-mean[a].mean(0))
            if len(diffs)>=2:
                out[str(val)] = dict(ids=len(diffs),delta=dict(zip(METHODS,ci(np.arange(len(diffs)),np.array(diffs)))))
    path = R/f'{tag}_strata.json'
    path.write_text(json.dumps(res,indent=2,allow_nan=False))
    return res


def plot(report,tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = dict(blur='Горизонтальное размытие',vertical='Вертикальное размытие',
                 diagonal='Диагональное размытие',dark='Затемнение',motion='Смаз по движению',
                 resolution='Снижение разрешения',occlusion='Перекрытие кисти',
                 combined='Размытие и затемнение',defocus='Расфокусировка',
                 jpeg12='JPEG 12',jpeg30='JPEG 30')
    fig,axes = plt.subplots(3,1,figsize=(10,10),height_ratios=[11,3,6])
    fig.subplots_adjust(left=.32,right=.77,top=.89,bottom=.085,hspace=.48)
    fig.suptitle('Восстановление кисти   /   Ridge + MLP',x=.035,y=.985,ha='left',fontsize=19)
    overall = report['overall']
    fig.text(.035,.937,f"Slovo   •   {overall['n']} интервалов   •   {overall['clips']} видео   •   {overall['ids']} ID   •   "
             + ('промежуточный срез' if tag=='partial' else 'полная серия'),color='#436067')
    for ax,key,title in zip(axes,['mode','length','signer'],['Искажение','Длина пропуска в кадрах','Шесть ID с наибольшим числом интервалов']):
        rows = list(report[key].items())
        if key=='mode':
            rows.sort(key=lambda p:p[1]['blend']['mm'][0])
        if key=='signer':
            rows = sorted(rows,key=lambda p:-p[1]['n'])[:6]
        for i,(label,v) in enumerate(rows):
            m,l,h = v['blend']['mm']
            ax.errorbar(m,i,xerr=[[m-l],[h-m]],fmt='o',color='#007970',capsize=3)
            ax.text(1.03,i,f"{m:.2f}   [{l:.2f}–{h:.2f}]",transform=ax.get_yaxis_transform(),va='center',fontsize=10)
        ax.set_yticks(range(len(rows)),[f"{names.get(k,k)}   ·   {v['n']}" for k,v in rows])
        ax.set(xlim=(3.5,10),ylim=(len(rows)-.5,-.5))
        ax.set_title(title,loc='left',weight='bold',pad=10)
        ax.axvline(overall['blend']['mm'][0],ls='--',color='#b16b34')
        ax.grid(axis='x',alpha=.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.text(.035,.015,'После точки указано число интервалов. Справа — MPJPE в мм и 95% ДИ. Пунктир — среднее по выборке.',fontsize=10)
    fig.savefig(R/f'{tag}_strata.png',dpi=150)
    plt.close(fig)




if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    tag = 'partial' if p.parse_args().partial else 'expanded'
    report = compute(tag)
    plot(report,tag)
    print(tag,report['counts'],report['overall'])
