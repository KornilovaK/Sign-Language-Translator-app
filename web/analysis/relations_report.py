"""Compare archived A3/A4 histories and A5/A6 console output."""
import argparse
import json
import re
import zipfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def parse(text):
    result={}
    for block in text.split('Namespace(')[1:]:
        name=re.search(r"run='([^']+)'",block)[1]
        if name not in ('tcn_v2_geometry_relations_static','tcn_v2_geometry_relations_dynamic'):
            continue
        epochs={}
        for i,part,line in re.findall(r'^(\d+) (train|val) (.*)',block,re.M):
            epochs.setdefault(int(i),dict(epoch=int(i)))[part]={
                k:float(v) for k,v in re.findall(r'(\w+)=([\d.e+-]+)',line)}
        rows=list(epochs.values())
        best=float(re.search(r'Best val macro F1 ([\d.]+)',block)[1])
        assert abs(max(r['val']['macro_f1'] for r in rows)-best)<1e-5
        result['A6' if 'dynamic=True' in block else 'A5']=rows
    return result


def run(archive,log,out):
    out.mkdir(exist_ok=True,parents=True)
    runs={}
    with zipfile.ZipFile(archive) as z:
        for key,suffix in [('A3','geometry'),('A4','both')]:
            runs[key]=[json.loads(s) for s in z.read(
                f'runs/tcn_v2_a05_{suffix}/history.jsonl').splitlines()]
    runs.update(parse(log.read_text(encoding='utf-8-sig')))
    assert set(runs)=={'A3','A4','A5','A6'}
    summary={}
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for (k,rows),color in zip(runs.items(),['#8496b6','#826098','#007557','#c55a28']):
        best=max(rows,key=lambda r:r['val']['macro_f1'])
        summary[k]=dict(best=best,epochs=len(rows),min_loss=min(rows,key=lambda r:r['val']['loss'])['epoch'])
        for ax,key in zip(axes,['macro_f1','loss']):
            ax.plot([r['epoch'] for r in rows],[r['val'][key] for r in rows],label=k,color=color,lw=1.7)
            if key=='macro_f1':
                ax.scatter(best['epoch'],best['val'][key],color=color)
    for ax,title in zip(axes,['Macro F1 на валидации','Loss на валидации']):
        ax.set(xlabel='Эпоха',title=title)
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(ncol=2,frameon=False)
    fig.savefig(out/'relations.png',dpi=160)
    (out/'relations.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('archive','log','out'):
        parser.add_argument(arg,type=Path)
    run(**vars(parser.parse_args()))
