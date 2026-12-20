"""Small exploratory head-only fine-tuning with signer-disjoint validation/test.

This is not a continuous sign-language translator and must not be deployed as such.
"""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from experiments.trainable_model import load_dequantized

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/slovo-experiment'
OUT = ROOT/'models/slovo-pilot-head.pt'
REPORT = DATA/'training-report.json'
IDS = [0, 2, 12, 1]
LABELS = ['я', 'ты', 'вы', 'школа']
EPOCHS = 60
SEED = 20261219
torch.manual_seed(SEED)
torch.set_num_threads(2)
manifest = json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
examples = {'train':[], 'val':[], 'test':[]}
for row in manifest['samples']:
    path = DATA/'features'/f'{row["video_id"]}.npz'
    if not path.exists():
        continue
    with np.load(path, allow_pickle=False) as d:
        x = d['x'].astype(np.float32)
    if x.shape != (20,126) or not np.isfinite(x).all():
        raise ValueError(f'Invalid input: {path}')
    examples[row['split']].append((x, IDS.index(row['class_id']), row['signer_id']))

for split, values in examples.items():
    counts = Counter(y for _,y,_ in values)
    if any(counts[c] < 1 for c in range(4)):
        raise SystemExit(f'Insufficient class coverage in {split}: {counts}')
    print(split,'samples',len(values),'per-class',{LABELS[k]:counts[k] for k in range(4)},'signers',len({s for _,_,s in values}),flush=True)
for a,b in [('train','val'),('train','test'),('val','test')]:
    assert not ({s for _,_,s in examples[a]} & {s for _,_,s in examples[b]}), 'Signer leakage'

def tensors(split):
    return (torch.from_numpy(np.stack([x for x,_,_ in examples[split]])),
            torch.tensor([y for _,y,_ in examples[split]], dtype=torch.long))

xtrain,ytrain=tensors('train')
xval,yval=tensors('val')
xtest,ytest=tensors('test')

def score(model, x, y):
    model.eval()
    with torch.no_grad():
        logits = model(x)
        chosen = logits[:, IDS]
        restricted = chosen.argmax(dim=1)
        full = logits.argmax(dim=1)
        targets = torch.tensor(IDS)[y]
        return {'count':len(y),
                'conditional_4_correct':int((restricted == y).sum()),
                'full_16_correct':int((full == targets).sum()),
                'conditional_loss':float(torch.nn.functional.cross_entropy(chosen,y)),
                'per_class':{LABELS[i]:{'correct':int(((restricted==y)&(y==i)).sum()),'total':int((y==i).sum())} for i in range(4)}}

baseline = load_dequantized()
# The test split is scored only after training and model selection below.
before_val = score(baseline,xval,yval)
model = load_dequantized()
for param in model.parameters():
    param.requires_grad = False
for param in model.dense2.parameters():
    param.requires_grad = True
optimizer = torch.optim.Adam(model.dense2.parameters(),lr=0.003,weight_decay=0.0001)
best_loss = float('inf')
best_epoch = 0
best_state = None
history=[]
for epoch in range(1,EPOCHS+1):
    model.train()
    optimizer.zero_grad()
    loss=torch.nn.functional.cross_entropy(model(xtrain)[:,IDS],ytrain)
    loss.backward()
    optimizer.step()
    val = score(model,xval,yval)
    history.append({'epoch':epoch,'train_loss':float(loss.detach()),'validation_loss':val['conditional_loss']})
    if val['conditional_loss'] < best_loss:
        best_loss=val['conditional_loss']
        best_epoch=epoch
        best_state=copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
before_test = score(baseline,xtest,ytest)
after_test = score(model,xtest,ytest)
after_val = score(model,xval,yval)
checkpoint={'state_dict':best_state,'source':'dequantized restored original + Slovo pilot head fine-tune',
            'labels':LABELS,'original_indices':IDS,'mapping_verified':False,
            'split_seed':SEED,'best_epoch':best_epoch,'deployment_ready':False}
torch.save(checkpoint, OUT)
report={'seed':SEED,'epochs':EPOCHS,'best_epoch':best_epoch,'learning_rate':0.003,
        'method':'frozen feature extractor; train last layer using 4-class restricted cross entropy',
        'label_mapping_unverified':True,'split_counts':{s:len(v) for s,v in examples.items()},
        'split_signers':{s:len({v[2] for v in values}) for s,values in examples.items()},
        'validation_before':before_val,'validation_after':after_val,'test_before':before_test,'test_after':after_test,
        'history':history,'caveats':['small sample, 3 held-out signers', 'conditional 4-class score excludes 12 original classes',
         'no evaluation of other 12 classes, catastrophic forgetting not ruled out',
         'tentative label mapping, no continuous signing or webcam evaluation', 'video resampling differs from webcam streaming']}
REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('best epoch',best_epoch,'validation loss',round(best_loss,4))
print('TEST baseline',before_test)
print('TEST fine-tuned',after_test)
print('Checkpoint:', OUT)
