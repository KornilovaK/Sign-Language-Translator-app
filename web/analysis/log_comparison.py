"""Extract matched epochs and validation-selected checkpoints from a console transcript."""
import json,re,sys
from pathlib import Path
from analysis.audit_train_quality import OUT

def main(file):
    runs={}
    for line in Path(file).read_text(encoding='utf-8-sig').splitlines():
        match=re.match(r'^\[\d+/\d+\] (\S+)',line)
        if match:
            name=match[1]
            d=runs[name]={}
        if re.match(r'^\d+ (train|val) ',line):
            i,part,*values=line.split()
            d.setdefault(int(i),{})[part]={k:float(v) for k,v in (item.split('=') for item in values)}
    lines=['# Slovo v2 — сравнение по логу','', 'Лучшие эпохи выбраны по validation macro F1 в доступном фрагменте.','',
           '| Запуск | Эпох в логе | Лучшая эпоха | Train top-1 | Val top-1 | Val macro F1 | Val loss |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name,d in runs.items():
        complete=[e for e,m in d.items() if 'train' in m and 'val' in m]
        if not complete:continue
        best=max(complete,key=lambda e:d[e]['val']['macro_f1'])
        t,v=d[best]['train'],d[best]['val']
        lines.append(f"| {name} | {len(complete)} | {best} | {t['top1']:.2%} | {v['top1']:.2%} | {v['macro_f1']:.2%} | {v['loss']:.3f} |")
    lines+=['','## Val macro F1 по эпохам','','| Эпоха | '+' | '.join(runs)+' |','|---|'+'---:|'*len(runs)]
    for e in sorted(set().union(*runs.values())):
        lines.append('| '+str(e)+' | '+' | '.join(format(d[e]['val']['macro_f1'],'.2%') if 'val' in d.get(e,{}) else '—' for d in runs.values())+' |')
    OUT.mkdir(exist_ok=True)
    (OUT/'learning.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':main(sys.argv[1])
