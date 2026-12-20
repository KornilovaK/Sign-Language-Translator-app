"""Static summary and sensitivity check for the atlas, no test data."""
import json
import numpy as np
import matplotlib.pyplot as plt
from analysis.variation_atlas import ROOT, DATA, extract, compare

def suspect(clip):
    # Conservative flag for abrupt exchanges, not an anatomical assignment.
    w=clip[2][:,:,0]
    travel=np.linalg.norm(w[1:]-w[:-1],axis=-1).sum(1)
    cross=np.linalg.norm(w[1:,::-1]-w[:-1],axis=-1).sum(1)
    return bool(np.any((travel>.45)&(cross<.35*travel)))

def main():
    from collections import Counter
    groups=json.loads((ROOT/'results.json').read_bytes())['groups']
    filtered=[];flagged=0;original=[]
    for (k,label),clips in extract(DATA/'balanced-v2/prepared'):
        if k!=2:continue
        clean=[c for c in clips if not suspect(c)]
        flagged+=len(clips)-len(clean)
        counts=Counter(c[0] for c in clean)
        if len(counts)<3 or sum(v>=2 for v in counts.values())<2:continue
        filtered.append(compare(clean,False)['dtw'])
        original.append(next(g['dtw'] for g in groups if g['label']==label and g['hands']==2))
    for ds in (original,filtered):
        x=np.array(ds)
        print('flags, classes, medians, across>within',flagged,len(x),np.median(x,axis=0),sum(x[:,1]>x[:,0]))
    fig,axes=plt.subplots(1,2,figsize=(12,5.6),sharex=True,sharey=True)
    fig.subplots_adjust(top=.76,bottom=.19,left=.08,right=.98,wspace=.14)
    fig.patch.set_facecolor('#f3f4ee')
    fig.text(.065,.91,'Как различаются повторы одного жеста',weight='bold',size=20,color='#183536')
    fig.text(.065,.845,'Slovo v2   /   Каждая точка — один класс. Выше диагонали различия между ID больше.',size=12,color='#405b59')
    for k,ax in enumerate(axes,1):
        g=[r for r in groups if r['hands']==k]
        x,y=np.array([r['dtw'] for r in g]).T
        ax.plot([0,5],[0,5],ls='--',color='#728b87',lw=1)
        ax.scatter(x,y,c=np.where(y>x,'#07786b','#c45927'),alpha=.72,s=26,linewidths=0)
        ax.set_title(('Одна кисть' if k==1 else 'Две кисти')+f'   ·   {sum(y>x)} из {len(g)} выше линии',loc='left',fontsize=12)
        ax.grid(alpha=.18);ax.set_axisbelow(True)
        ax.spines[['right','top','left','bottom']].set_visible(False)
        ax.set_xlabel('Расстояние внутри ID');ax.set_aspect('equal',adjustable='box')
        ax.set_xlim(0,5);ax.set_ylim(0,5)
        print('max',max(x.max(),y.max()))
    axes[0].set_ylabel('Расстояние между ID')
    fig.text(.065,.04,'Расстояния после DTW  ·  Группы выделены по видимости кистей в кадре  ·  Четыре метки входят в обе группы',size=10)
    fig.savefig(ROOT/'overview.png',dpi=150)
if __name__=='__main__':main()
