"""Summary plot for the full-window benchmark."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analysis.sequence_eval import ROOT, METHODS, LENGTHS

LABELS={'Linear':'Линейная','Spline':'Кубический сплайн','PCHIP':'PCHIP',
        'Kinematic':'Кинематическая','Kalman':'Калман (сглаживание)',
        'BiGRU':'BiGRU','TCN':'Masked TCN','Graph':'Граф + TCN'}


def plot():
    res=json.loads((ROOT/'report.json').read_bytes())
    names=sorted(LABELS,key=lambda n:res[n]['error'][0],reverse=True)
    fig,axes=plt.subplots(1,3,figsize=(15,5.6),layout='constrained',
                         gridspec_kw={'width_ratios':[1.15,1,1]})
    fig.suptitle('Slovo    /    9 061 видео    ·    135 915 пропусков    ·    67 исполнителей',
                 fontweight='bold',fontsize=16,color='#16354a')
    colors={'Linear':'#818895','Kalman':'#d35d31','BiGRU':'#355fa5','TCN':'#00816b','Graph':'#914993'}
    for ax in axes:
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',alpha=.18)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    ax=axes[0]
    for i,k in enumerate(names):
        v,lo,hi=100*np.array(res[k]['error'])
        c=colors.get(k,'#607789')
        ax.plot([lo,hi],[i,i],lw=3,color=c)
        ax.scatter(v,i,color=c,s=50,zorder=4)
        ax.text(hi+.04,i,f'{v:.2f}',va='center',fontsize=10)
    ax.set_yticks(range(len(names)),[LABELS[k] for k in names])
    ax.set_xlim(right=max(res[k]['error'][2] for k in names)*100+.42)
    ax.set_title('Средняя ошибка и 95% ДИ',pad=16)
    ax.set_xlabel('% ширины плеч · меньше лучше')
    for k,c in colors.items():
        e=np.load(ROOT/f'{k}-errors.npy')
        axes[1].plot(LENGTHS,100*(np.nanmax(e,3)<.05).mean((0,2)),'.-',lw=2,color=c,label=LABELS[k])
        axes[2].plot(range(1,10),100*e[:,4].mean((0,1)),'.-',lw=2,color=c)
    axes[1].set(xticks=LENGTHS,ylim=(0,105),xlabel='Длительность пропуска, кадров',ylabel='% пропусков')
    axes[1].set_title('Все кадры прошли порог 5%',pad=16)
    axes[1].legend(loc='lower left',frameon=False,fontsize=9)
    axes[2].set(xticks=range(1,10),xlabel='Позиция внутри пропуска',ylabel='Ошибка, % ширины плеч')
    axes[2].set_title('Пропуск длиной 9 кадров',pad=16)
    fig.savefig(ROOT/'comparison.png',dpi=155)


if __name__=='__main__':
    plot()
