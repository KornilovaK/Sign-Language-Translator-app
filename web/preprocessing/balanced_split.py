"""Create an independent v2 benchmark from official Slovo metadata only."""
import csv
import json
import hashlib
from collections import Counter
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import eye, hstack, block_diag
from preprocessing.slovo_data import DATA, PARTS, VERSION, read, split

def solve(a,cap):
    n=a.shape[1]
    lb=np.zeros((3,n))
    lb[0,a.sum(0)>cap]=1
    constraints=[LinearConstraint(hstack([eye(n)]*3),1,1)]
    for matrix,minima in [(a,[10,1,1]),(a>0,[2,1,1])]:
        constraints.append(LinearConstraint(block_diag([matrix.astype(float)]*3),
                           np.repeat(minima,len(a)),np.inf))
    constraints.append(LinearConstraint(block_diag([a.sum(0,keepdims=True)]*3),
                                        [14000,2200,2200],[16000,3200,3200]))
    constraints.append(LinearConstraint(block_diag([np.ones((1,n))]*3),[85,40,40],np.inf))
    result=milp(np.zeros(3*n),integrality=1,bounds=Bounds(lb.ravel(),1),
                constraints=constraints,options={'time_limit':45})
    if result.x is None:
        print(cap,result.message,flush=True)
        return None
    return result.x.reshape(3,n).argmax(0)

def main():
    if VERSION!='v1': raise ValueError('Use original v1 metadata to generate version 2')
    rows=read()
    path=DATA/'author_annotations.csv'
    with path.open(encoding='utf-8-sig') as f:
        official=list(csv.DictReader(f,delimiter='\t'))
    by_id={x['attachment_id']:x for x in official}
    assert len(by_id)==len(official)==len(rows)
    for r in rows:
        o=by_id[r['video_id']]
        assert (r['signer_id'],r['gloss'],r['split'])==(o['user_id'],o['text'],'train' if o['train']=='True' else 'test')
    people=sorted({r['signer_id'] for r in rows})
    labels=sorted({r['label'] for r in rows})
    a=np.zeros((len(labels),len(people)),int)
    for r in rows:a[labels.index(r['label']),people.index(r['signer_id'])]+=1
    variants={'original':np.array([next(PARTS.index(r['partition']) for r in rows if r['signer_id']==p) for p in people])}
    for cap in (225,400):
        z=solve(a,cap)
        if z is not None:variants[str(cap)]=refine(a,z,cap)
    for name,z in variants.items():
        print(name)
        for i in range(3):
            b=a[:,z==i]
            print(PARTS[i],b.sum(),b.shape[1],b.sum(0).max(),b.sum(1).min(),(b>0).sum(1).min(),(b.sum(1)==1).sum())
    return rows,people,labels,a,variants

def refine(a,z,cap):
    rng=np.random.default_rng(20261220)
    z=z.copy()
    # Pairwise swaps and single moves optimize coverage without reading landmarks.
    counts=np.stack([a[:,z==i].sum(1) for i in range(3)])
    distinct=np.stack([(a[:,z==i]>0).sum(1) for i in range(3)])
    sizes=np.bincount(z)
    eligible=np.flatnonzero(a.sum(0)<=cap)
    target=a.sum(1)*.145
    def score(c,d,s):
        if (c[0]<10).any() or (c[1:]<1).any() or (d[0]<2).any():return np.inf
        totals=c.sum(1)
        if min(s)<40 or s[0]<85 or min(totals[1:])<2200 or max(totals[1:])>3200 or not 14000<=totals[0]<=16000:return np.inf
        return (8*(c[1:]==1).sum()+3*(d[1:]==1).sum()+5*(d[0]==2).sum()
                +np.abs(c[1:]-target).sum()+abs(totals[1]-totals[2])*.6
                +abs(s[1]-s[2])*2)
    value=score(counts,distinct,sizes)
    best,chosen=value,z.copy()
    for k,(i,j) in enumerate(rng.choice(eligible,(35000,2))):
        u,v=z[i],z[j]
        if u==v:continue
        swap=k%3!=0
        diff=a[:,i]-(a[:,j] if swap else 0)
        delta=(a[:,i]>0).astype(int)-((a[:,j]>0) if swap else 0)
        c,d,s=counts.copy(),distinct.copy(),sizes.copy()
        c[u]-=diff
        c[v]+=diff
        d[u]-=delta
        d[v]+=delta
        if not swap:
            s[u]-=1
            s[v]+=1
        new=score(c,d,s)
        if new<=value or rng.random()<np.exp((value-new)/max(0.1,35*(1-k/35000))):
            counts,distinct,sizes,value=c,d,s,new
            z[i]=v
            if swap:z[j]=u
            if new<best:best,chosen=value,z.copy()
    return chosen


def save(rows,people,labels,a,variants):
    dest=DATA/'balanced-v2'
    dest.mkdir(exist_ok=True)
    reports=['# Slovo · группировка по user_id','',
             'Проверены 20 400 строк annotations.csv по attachment_id, user_id, text и train. ID идентифицирует аккаунт. Универсальность соответствия одному физическому лицу не подтверждена.',
             '', 'Источник https://www.kaggle.com/datasets/kapitanov/slovo · SHA-256 '+hashlib.sha256((DATA/'author_annotations.csv').read_bytes()).hexdigest(),
             '','|Вариант|Часть|Клипы|ID|Макс. доля ID|Эффективное число ID¹|Мин. клипов на класс|Классов с 1 клипом|Классов с 1 ID|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,z in variants.items():
        for i,part in enumerate(PARTS):
            b=a[:,z==i]
            freq=b.sum(0)/b.sum()
            reports.append(f'|{name}|{part}|{b.sum()}|{b.shape[1]}|{freq.max():.2%}|{1/(freq@freq):.1f}|{b.sum(1).min()}|{(b.sum(1)==1).sum()}|{((b>0).sum(1)==1).sum()}|')
    z=variants['225']
    owners={p:PARTS[i] for p,i in zip(people,z)}
    for r in rows:r['partition']=owners[r['signer_id']]
    groups,_=split(rows)
    for part,group in groups.items():
        (dest/(part+'.json')).write_text(json.dumps(group,ensure_ascii=False),encoding='utf8')
    reports+=['','¹ Обратная сумма квадратов долей. Версия v2 использует вариант 225. Число обозначает лимит записей одного ID в val/test. Учитываются все клипы, включая no_event. Разбиение по исходным ID без повторного разделения фрагментов. Оценка модели требует обучения заново.',
              '','|Класс|Train|Val|Test|ID train|ID val|ID test|','|---|---:|---:|---:|---:|---:|---:|']
    for j,label in enumerate(labels):
        parts=[a[j,z==i] for i in range(3)]
        reports.append('|'+label+'|'+'|'.join(map(str,[b.sum() for b in parts]+[np.count_nonzero(b) for b in parts]))+'|')
    (dest/'README.md').write_text('\n'.join(reports)+'\n',encoding='utf8')

if __name__=='__main__':
    save(*main())
