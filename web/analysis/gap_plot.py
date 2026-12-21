"""Render held-out gap metrics with signer bootstrap intervals."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis.gap_study import OUT, LENGTHS


def plot():
    r = json.loads((OUT/'report.json').read_bytes())
    fig, axes = plt.subplots(1, 2, figsize=(12,5.2),layout='constrained')
    fig.suptitle(f"Slovo   /   {r['clips']:,} видео   ·   {r['signers']} исполнителей   ·   95% ДИ по исполнителям".replace(',',' '),
                 fontsize=15,fontweight='bold',color='#162e40')
    for ax in axes:
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',alpha=.22)
        ax.set_axisbelow(True)
    ax = axes[0]
    for key,color,label in [('one','#15765f','Одна кисть'),('both','#aa4c23','Обе кисти')]:
        a,b,c = 100*np.array([r['gaps'][key][str(l)]['success'] for l in LENGTHS]).T
        ax.fill_between(LENGTHS,b,c,color=color,alpha=.13)
        ax.plot(LENGTHS,a,'o-',color=color,lw=2.2,label=label)
    ax.set(xticks=LENGTHS,ylim=(0,105),xlabel='Пропуск, кадров при 30 кадрах/с',ylabel='Доля успешных восстановлений, %')
    ax.set_title('Интерполяция в центре пропуска',pad=15)
    ax.legend(frameon=False,loc='lower left')
    ax = axes[1]
    for i,k in enumerate(('V3','LR','MLP','CatBoost')):
        a,b,c = r['all'][k]['auc']
        ax.plot([b,c],[i,i],lw=3,color='#6498ae')
        ax.scatter(a,i,s=62,color='#163c54',zorder=3)
        ax.annotate(f'{a:.3f}',(a,i),xytext=(0,11),textcoords='offset points',ha='center')
    ax.set(yticks=range(4),yticklabels=['Эвристика V3','Логистическая регрессия','MLP','CatBoost'],ylim=(-.5,3.6),xlabel='AUROC')
    ax.set_title('Оценка надёжности восстановления',pad=15)
    fig.savefig(OUT/'comparison.png',dpi=165)


if __name__=='__main__':
    plot()
