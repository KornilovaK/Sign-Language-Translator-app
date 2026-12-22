"""Local CPU feasibility only. No test split, accuracy claims or trained models."""
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from architectures.skeleton_candidates import candidate
from preprocessing.slovo_data import DATA
from training.series_d import render


def main():
    torch.set_num_threads(1)
    root = DATA/'series-d'
    cfg = json.loads((root/'config.json').read_bytes())
    with np.load(root/'stats.npz') as z:
        mean,std = z['mean'],z['std']
    off = np.load(root/'train_offsets.npy')
    xs = [np.load(root/f'train{k}.npy',mmap_mode='r') for k in ('','_fused','_world','_flags')]
    ids = [np.argmin(abs(np.diff(off)-np.quantile(np.diff(off),q))) for q in (.5,.95)]
    clips = [torch.from_numpy(render('D6',*(x[off[i]:off[i+1]] for x in xs),mean,std)) for i in ids]
    lengths = torch.tensor(list(map(len,clips)))
    batch = torch.nn.utils.rnn.pad_sequence(clips,batch_first=True)
    labels = json.loads((root/'train.json').read_bytes())
    target = torch.tensor([labels[i]['target'] for i in ids])
    cpu = next((l.split(':')[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
                if l.startswith('model name')),platform.machine()) if Path('/proc/cpuinfo').exists() else platform.machine()
    result = dict(cpu=cpu,torch=torch.__version__,threads=1,frames=lengths.tolist(),models={})
    for name in ('tcn','separable','bigru','attention','graph','adaptive_gcn','multi_gcn'):
        torch.manual_seed(20261220)
        model = candidate(name,len(cfg['labels']),mean,std)
        loss = torch.nn.functional.cross_entropy(model(batch,lengths),target)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if hasattr(model,'project'):
            assert model.project.weight.grad[:,5:8].abs().sum()>0
        else:
            assert model.model.input.world.weight.grad.abs().sum()>0
        torch.optim.AdamW(model.parameters(),lr=.001).step()
        model.eval()
        stats = dict(params=sum(p.numel() for p in model.parameters()))
        with torch.inference_mode():
            both = model(batch,lengths)
            for j,x in enumerate(clips):
                args = (x[None],lengths[j:j+1])
                torch.testing.assert_close(model(*args)[0],both[j],atol=2e-5,rtol=1e-4)
                for _ in range(20):
                    model(*args)
                times = []
                for _ in range(150):
                    t = time.perf_counter_ns()
                    model(*args)
                    times.append((time.perf_counter_ns()-t)/1e6)
                stats[str(len(x))] = np.percentile(times,[50,95]).round(3).tolist()
        result['models'][name]=stats
    print(json.dumps(result,indent=2))
    (root.parent/'architecture_pilot.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
