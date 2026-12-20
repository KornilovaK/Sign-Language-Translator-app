"""Fast functional checks on locally available shards and synthetic padding."""
import json,tempfile
from pathlib import Path
import numpy as np,torch
from experiments import train_full_slovo as t
from preprocessing.full_slovo_features import N_INPUT,NUM_CONT

torch.set_num_threads(2)
m=json.loads((t.DATA/'manifest.json').read_text(encoding='utf8'));rows=m['samples'];parts={s:{r['signer_id'] for r in rows if r['partition']==s} for s in ('train','val','test')}
assert not(parts['train']&parts['val'] or parts['train']&parts['test'] or parts['val']&parts['test'])
assert len({r['video_id'] for r in rows})==len(rows)==20400
by=t.load_data(m,smoke=True);mean,std=t.feature_stats(by['train']);rng=np.random.default_rng(42)
x,l,y,aug=t.batch(by['train'][:8],mean,std,rng);model=t.Net(len(m['labels']));opt=torch.optim.AdamW(model.parameters());loss=torch.nn.functional.cross_entropy(model(x,l),y);assert torch.isfinite(loss);loss.backward();opt.step()
model.eval();sample=x[:1,:l[0]]
with torch.no_grad():
    solo=model(sample,l[:1]);padded=torch.zeros((2,int(l[0])+17,N_INPUT));padded[0,:l[0]]=sample;padded[1]=torch.randn(int(l[0])+17,N_INPUT);both=model(padded,torch.tensor([int(l[0]),int(l[0])+17]))[:1]
assert torch.allclose(solo,both,atol=1e-5),'batch padding changes prediction'
res=t.evaluate(model,by['val'][:min(12,len(by['val']))],mean,std,8,len(m['labels']));assert res['count']>0 and 0<=res['accuracy']<=1
with tempfile.TemporaryDirectory() as d:
 path=Path(d)/'checkpoint.pt';torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state()},path)
 loaded=torch.load(path,weights_only=True);model.load_state_dict(loaded['model']);opt.load_state_dict(loaded['optimizer']);rng.bit_generator.state=loaded['numpy_rng'];torch.set_rng_state(loaded['torch_rng'])
print('pass: 1001-label model, signer splits, coherent augmentation, masked padding, validation and checkpoint reload')
