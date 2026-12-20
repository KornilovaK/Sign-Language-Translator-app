"""Propose signer-disjoint split optimized for per-class stratification.

Only metadata and label counts enter optimization. Does not alter active
manifest, use landmarks or inspect model results. No claim of global optimum.
"""
import collections,json,math,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/slovo-full-study'
m=json.loads((DATA/'manifest.json').read_text(encoding='utf8'));rows=m['samples'];people=sorted({r['signer_id'] for r in rows});labels=sorted({r['gloss'] for r in rows});pi={s:i for i,s in enumerate(people)};li={s:i for i,s in enumerate(labels)}
mat=np.zeros((len(people),len(labels)),np.int16)
for r in rows:mat[pi[r['signer_id']],li[r['gloss']]]+=1
total=mat.sum(0).astype(np.int32);target=total*.20;weight=np.ones(len(labels),np.float32);weight[li['no_event']]=.05
prev={r['signer_id'] for r in json.loads((ROOT/'data/slovo-extended/manifest.json').read_text(encoding='utf8'))['samples']}
# Seed from the existing exploratory alternative. Class labels have not been merged.
prior=json.loads((DATA/'manifest-alternative-draft.json').read_text(encoding='utf8'));initial={r['signer_id']:{'train':0,'val':1,'test':2}[r['partition']] for r in prior['samples']}
assign=np.array([initial[x] for x in people],np.int8);rng=np.random.default_rng(20261220)

def counts(a):return np.stack([mat[a==i].sum(0).astype(np.int32) for i in range(3)])
def score(c,a):
    missing=(c==0).sum();under=np.maximum(6-c[0],0).sum();deviation=((np.abs(c[1]-target)+np.abs(c[2]-target))*weight).sum()
    size=abs(c[1].sum()-len(rows)*.20)+abs(c[2].sum()-len(rows)*.20)
    person_count=np.bincount(a,minlength=3);small=np.maximum(20-person_count[1:],0).sum()
    return float(4000*missing+500*under+deviation+.02*size+1000*small)
C=counts(assign);value=score(C,assign);best=(value,assign.copy(),C.copy());start=time.monotonic();ITERS=200000
for k in range(ITERS):
    i=int(rng.integers(len(people)));j=int(rng.integers(len(people)));old_i=int(assign[i]);old_j=int(assign[j])
    if i==j or old_i==old_j:continue
    # Swapping signers preserves number of people in each partition.
    C[old_i]-=mat[i];C[old_j]+=mat[i];C[old_j]-=mat[j];C[old_i]+=mat[j]
    assign[i]=old_j;assign[j]=old_i;v=score(C,assign)
    temp=max(1.,80*(1-k/ITERS));accept=v<=value or rng.random()<math.exp(min(0.,(value-v)/temp))
    if accept:
        value=v
        if v<best[0]:best=(v,assign.copy(),C.copy())
    else:
        assign[i]=old_i;assign[j]=old_j;C[old_i]+=mat[i];C[old_j]-=mat[i];C[old_j]+=mat[j];C[old_i]-=mat[j]
    if (k+1)%50000==0:print('steps',k+1,'best score',round(best[0],1),'missing',int((best[2]==0).sum()),'elapsed',round(time.monotonic()-start,1),flush=True)
a=best[1];C=best[2];mapping={s:['train','val','test'][int(a[i])] for i,s in enumerate(people)}
for r in rows:r['partition']=mapping[r['signer_id']]
sets={s:{r['signer_id'] for r in rows if r['partition']==s} for s in ('train','val','test')};assert not(sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'])
source_pairs={r['video_id']:r for r in rows};assert all(r['partition']==source_pairs[r['video_id'][2:]]['partition'] for r in rows if r['video_id'].startswith('no') and r['video_id'][2:] in source_pairs)
m['splitting']='DRAFT: group-disjoint metadata-only signer-swap optimization; prioritize all-label coverage, >=6 train examples, and approx 60/20/20 per class; previous signer history retained as caveat';m['seed']=20261220;m['draft']=True;m['optimization']='200000 seeded pair swaps, no global optimum claim';m['prior_signers_in_validation']=len(prev&sets['val']);m['prior_signers_in_test']=len(prev&sets['test'])
(DATA/'manifest-stratified-draft.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
with (DATA/'СТРАТИФИКАЦИЯ_ПО_ЛЮДЯМ.md').open('w',encoding='utf8') as f:
 f.write('# Предварительное стратифицированное разбиение по исполнителям\n\nВ одном разделе — все ролики одного исполнителя; ID `no...` и исходная запись тоже остаются вместе. Это черновик без объединения меток и без обучения. Предшествующие участники не исключались: это не полностью новый тест для исследовательских решений, принятых ранее.\n\n| Метка | Обучение | Валидация | Тест |\n|---|---:|---:|---:|\n')
 for name in sorted(labels,key=lambda x:(x.casefold(),x)):
  j=li[name];f.write(f'| {name.replace("|",chr(92)+"|")} | {C[0,j]} | {C[1,j]} | {C[2,j]} |\n')
for i,s in enumerate(('train','val','test')):
 c=C[i];subset=[r for r in rows if r['partition']==s];fresh=[r for r in subset if r['signer_id'] not in prev]
 print(s,'videos',len(subset),'signers',len(sets[s]),'classes',int((c>0).sum()),'zero_classes',int((c==0).sum()),'min',int(c.min()),'prior_signers',len(sets[s]&prev),'fresh_videos',len(fresh),'fresh_classes',len({r['gloss'] for r in fresh}),'distribution',dict(sorted(collections.Counter(c.tolist()).items())),flush=True)
for label in ('я','Я','ты','вы','школа','Привет!','любить','no_event'):
 j=li[label];print(label,*C[:,j].tolist(),flush=True)
print('elapsed',round(time.monotonic()-start,1),'saved draft only',flush=True)
