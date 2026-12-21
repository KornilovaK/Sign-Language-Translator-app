"""Render comparisons without mixing cohorts."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analysis.adaptive_data import DEST


def plot():
    report=json.loads((DEST/'report.json').read_bytes())
    p=report['policies']
    c=report['context']
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    fig.suptitle('Slovo   /   Ошибка за весь пропуск, % ширины плеч   ·   меньше лучше',
                 fontsize=15,fontweight='bold',color='#15384d')
    for ax in axes:
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
    ax=axes[0]
    for k,label,color in [('Linear','Линейная','#8c8c93'),('Kalman','Калман','#be5835'),
                          ('BiGRU','BiGRU','#325fa0'),('CatBoost','CatBoost','#00775b'),
                          ('Oracle','Oracle','#684079')]:
        ax.plot([1,3,5,7,9],100*np.array(p[k]['by_gap']),'.',lw=2,label=label,color=color,
                ls='--' if k=='Oracle' else '-')
    ax.set(xticks=[1,3,5,7,9],xlabel='Длина пропуска, кадров',title='Окно 11 кадров   ·   9 061 видео')
    ax.legend(frameon=False)
    ax=axes[1]
    for k,label,color in [('Kalman','Калман','#be5835'),('BiGRU','BiGRU','#325fa0'),
                          ('PCHIP','PCHIP','#95713e'),('TCN','TCN','#00775b'),('Graph','Граф + TCN','#684079')]:
        ax.plot([11,21,31,41],[100*c[str(s)]['common'][k]['error'][0] for s in (11,21,31,41)],
                'o-',lw=2,label=label,color=color)
    ax.set(xticks=[11,21,31,41],xlabel='Длина окна, кадров',title='Общая выборка · 551 видео   ·   все длины пропусков')
    ax.legend(frameon=False,loc='center right',ncol=2,fontsize=9)
    fig.savefig(DEST/'comparison.png',dpi=160)


if __name__=='__main__':
    plot()
