"""Train one experimental 16-way candidate after selecting preprocessing on validation.

Does not open the pilot test or the fresh test; model selection is validation-only.
The source labels and Android output mapping remain provisional.
"""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from experiments.trainable_model import load_dequantized

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/slovo-experiment'
manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
torch.manual_seed(20261219)
torch.set_num_threads(2)
classes=[0,2,12,1]
examples={s:[] for s in ('train','val')}
for row in manifest['samples']:
    if row['split'] not in examples:continue
    p=DATA/'features'/f'{row["video_id"]}.npz'
    if not p.exists():continue
    with np.load(p,allow_pickle=False) as d:
        points=d['world_xyz'][d['present'].any(axis=1)]
    if len(points)<20:continue
    ix=np.linspace(0,len(points)-1,20).round().astype(int)
    x=points[ix,::-1,:].reshape(20,126).copy().astype('float32')
    examples[row['split']].append((x,row['class_id'],row['signer_id']))
assert not ({r[2] for r in examples['train']} & {r[2] for r in examples['val']})
def batch(split):
    rows=examples[split]
    return torch.from_numpy(np.stack([r[0] for r in rows])),torch.tensor([r[1] for r in rows])
xt,yt=batch('train');xv,yv=batch('val')
def score(model,x,y):
    model.eval()
    with torch.no_grad():
        logits=model(x);restricted=torch.tensor(classes)[logits[:,classes].argmax(1)]
        return {'count':len(y),'full16_correct':int((logits.argmax(1)==y).sum()),
                'restricted4_correct':int((restricted==y).sum()),
                'loss16':float(torch.nn.functional.cross_entropy(logits,y))}
baseline=load_dequantized();before=score(baseline,xv,yv)
model=load_dequantized()
for p in model.parameters():p.requires_grad=False
for p in model.dense2.parameters():p.requires_grad=True
opt=torch.optim.Adam(model.dense2.parameters(),lr=0.001)
anchor_w=model.dense2.weight.detach().clone();anchor_b=model.dense2.bias.detach().clone()
best=None
for epoch in range(1,101):
    model.train();opt.zero_grad();logits=model(xt)
    loss=torch.nn.functional.cross_entropy(logits,yt)
    # Softly constrain the original final layer; this does not prove retention.
    loss=loss+0.01*((model.dense2.weight-anchor_w).square().mean()+(model.dense2.bias-anchor_b).square().mean())
    loss.backward();opt.step();v=score(model,xv,yv)
    rank=(-v['full16_correct'],v['loss16'])
    if best is None or rank<best[0]:best=(rank,epoch,copy.deepcopy(model.state_dict()),v)
best_rank,best_epoch,state,after=best
dest=ROOT/'models/slovo-corrected-head.pt'
torch.save({'state_dict':state,'classes':classes,'candidate_mapping_verified':False,
 'preprocessing':{'mirrored':True,'swap_hands':True,'window':'uniform_detected_20'},
 'best_epoch':best_epoch,'deployment_ready':False},dest)
report={'preprocessing_chosen_using_validation':True,'training':'16-way cross entropy; frozen feature extractor, train final head',
 'epochs':100,'lr':0.001,'best_epoch':best_epoch,'train_count':len(yt),'val_count':len(yv),
 'baseline_validation':before,'candidate_validation':after,
 'validation_signers':len({x[2] for x in examples['val']}),
 'limitations':['four classes only; mappings unverified','other classes have no labeled training examples',
   'not evaluated for original-class retention or continuous signing', 'fresh-test must remain unused for selection']}
(DATA/'diagnostics/corrected-training-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print('validation baseline',before)
print('validation candidate',after,'best epoch',best_epoch)
print('candidate saved',dest)
