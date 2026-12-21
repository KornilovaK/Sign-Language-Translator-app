"""Compare coverage and observed failure for both matched contexts."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analysis.classic_gate import OUT


def plot():
    d=json.loads((OUT/'report.json').read_bytes())
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    fig.suptitle('Slovo    /    Когда стоит восстанавливать пропуск?',fontweight='bold',fontsize=15,color='#16354a')
    for ax in axes:
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
    ax=axes[0]
    for key,label,color in [('same_train11','11 кадров','#8e5e3c'),('21','21 кадр','#00775b')]:
        rows=d[key]['thresholds'].values()
        x=np.array([v['coverage'][0] for v in rows])*100
        y,lo,hi=100*np.array([v['failure'] for v in rows]).T
        ax.fill_between(x,lo,hi,color=color,alpha=.11)
        ax.plot(x,y,'o-',c=color,ms=4,label=label)
    ax.set(xlabel='Принято пропусков, %',ylabel='Неудачных среди принятых, %',
           title='Одинаковые 3 560 видео  ·  95% ДИ')
    ax.legend(frameon=False)
    ax=axes[1]
    x=np.arange(5)
    for i,(t,label,color) in enumerate([('0.05','Порог 0,05','#00775b'),('0.2','Порог 0,20','#5e87af')]):
        y=100*np.array([v[t]['coverage'][0] for v in d['fallback']['gaps'].values()])
        bars=ax.bar(x+(i-.5)*.39,y,width=.37,color=color,label=label)
        ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=3)
    ax.set(xticks=x,xticklabels=[1,3,5,7,9],ylim=(0,112),xlabel='Длина пропуска, кадров',
           ylabel='Принято пропусков, %',title='21 кадр при наличии, иначе 11  ·  9 061 видео')
    ax.legend(frameon=False,loc='upper right')
    fig.savefig(OUT/'coverage.png',dpi=155)


if __name__=='__main__':
    plot()
