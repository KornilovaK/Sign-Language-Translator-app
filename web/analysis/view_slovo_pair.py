"""Show unaugmented skeletons from prepared data."""
from preprocessing.slovo_data import *

def show_pair(a,b,example=0):
    import matplotlib.pyplot as plt
    stats=np.load(OUT/'stats.npz')
    records={a:[],b:[]}
    for part in PARTS:
        rows=json.loads((OUT/f'{part}.json').read_text())
        x=np.load(OUT/f'{part}.npy',mmap_mode='r')
        off=np.load(OUT/f'{part}_offsets.npy')
        for i,r in enumerate(rows):
            if r['source'] in records and r['hand_frames']:
                records[r['source']].append((r['signer'],x[off[i]:off[i+1]]))
    shared=set(s for s,_ in records[a]) & set(s for s,_ in records[b])
    fig,axes=plt.subplots(2,7,figsize=(14,4))
    for label,row in zip((a,b),axes):
        options=sorted(records[label],key=lambda item:(item[0] not in shared,item[0]))
        who,x=options[example%len(options)]
        for ax,j in zip(row,np.linspace(0,len(x)-1,7).round().astype(int)):
            v=x[j,:220]*stats['std']+stats['mean']
            if x[j,224]:
                q=v[210:].reshape(5,2)
                ax.plot(*q[[3,1,2,4]].T,color='grey')
                ax.scatter(*q[0],color='black')
            for k,col in enumerate(['teal','coral']):
                if x[j,222+k]:
                    hand=v[126:210].reshape(2,21,2)[k]
                    for i in range(1,21,4):
                        ax.plot(*hand[[0,i,i+1,i+2,i+3]].T,color=col,lw=1)
            ax.set(xlim=(-1.65,1.65),ylim=(1.8,-1.6),aspect='equal')
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(label+' / '+who[:5])
    fig.tight_layout()
    return fig
