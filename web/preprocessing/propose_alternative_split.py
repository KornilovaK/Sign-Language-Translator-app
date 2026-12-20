"""Generate a draft signer-disjoint split, without replacing the active manifest.

Makes previously encountered people eligible for validation/test; those
results are exploratory and not a fully untouched final evaluation.
"""
import json,collections
from pathlib import Path
import numpy as np,torch

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/slovo-full-study';src=DATA/'manifest.json';m=json.loads(src.read_text(encoding='utf8'));rows=m['samples']
classes=sorted({r['gloss'] for r in rows});people=sorted({r['signer_id'] for r in rows});ci={x:i for i,x in enumerate(classes)};pi={x:i for i,x in enumerate(people)}
mat=np.zeros((len(people),len(classes)),np.int16)
for r in rows:mat[pi[r['signer_id']],ci[r['gloss']]]+=1
rng=np.random.default_rng(24);n=round(len(people)*.15);total=mat.sum(0);best=None
for _ in range(10000):
    order=rng.permutation(len(people));v=order[:n];t=order[n:n*2];vc=mat[v].sum(0);tc=mat[t].sum(0);tr=total-vc-tc
    if (tr==0).any():continue
    score=300*((vc==0).sum()+(tc==0).sum())+100*np.maximum(8-tr,0).sum()+5*(np.maximum(2-vc,0).sum()+np.maximum(2-tc,0).sum())+.05*(abs(vc.sum()-len(rows)*.15)+abs(tc.sum()-len(rows)*.15))
    if best is None or score<best[0]:best=(score,v.copy(),t.copy())
if best is None:raise ValueError('no candidate')
val={people[i] for i in best[1]};test={people[i] for i in best[2]}
prev={r['signer_id'] for r in json.loads((ROOT/'data/slovo-extended/manifest.json').read_text(encoding='utf8'))['samples']}
warm=torch.load(ROOT/'models/full-slovo-augmented-warmup.pt',map_location='cpu',weights_only=True);warmids=set(warm['sample_ids']);warm_leak=0
for r in rows:
    r['partition']='val' if r['signer_id'] in val else 'test' if r['signer_id'] in test else 'train'
    warm_leak+=r['video_id'] in warmids and r['partition']!='train'
m['splitting']='DRAFT: all people eligible; seeded metadata-only optimization for class coverage and retaining >=8 training examples where feasible; prior experiment participants allowed in validation/test; never a pristine test'
m['draft']=True;m['seed']=24;m['prior_experiment_signers_in_validation']=len(prev&val);m['prior_experiment_signers_in_test']=len(prev&test);m['previous_warmup_videos_outside_train']=warm_leak
out=DATA/'manifest-alternative-draft.json';out.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
counts=collections.defaultdict(collections.Counter)
for r in rows:counts[r['gloss']][r['partition']]+=1
with (DATA/'СПИСОК_КЛАССОВ_ВАРИАНТ_B.md').open('w',encoding='utf8') as f:
 f.write('# Вариант B: предварительные количества по классам\n\nТолько предложение, действующее разбиение не менялось. Ранее использованные люди присутствуют в валидации и тесте. Чекпоинт пробного обучения несовместим с этим разбиением.\n\n| Метка | Всего | Обучение | Валидация | Тест |\n|---|---:|---:|---:|---:|\n')
 for k in sorted(counts,key=lambda x:(x.casefold(),x)):
  v=counts[k];name=k.replace('|','\\|').replace('\n',' ');f.write(f'| {name} | {sum(v.values())} | {v["train"]} | {v["val"]} | {v["test"]} |\n')
for split in ('train','val','test'):
 r=[x for x in rows if x['partition']==split];c=collections.Counter(x['gloss'] for x in r)
 print(split,'videos',len(r),'signers',len({x['signer_id'] for x in r}),'classes',len(c),'counts',sorted(collections.Counter(c.values()).items()))
print('prior signers val/test',len(prev&val),len(prev&test),'warmup examples outside train',warm_leak,'draft',out)
