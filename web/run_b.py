"""Copy beside run_overnight.py in the frozen v2 export. No test-set evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from run_overnight import ROOT, DATA, lock_queue, save

SEED = 20261220
JOBS = {
    'B1': ['--smoothing', '0.05'],
    'B2': ['--smoothing', '0.1'],
    'B3': ['--dropout', '0.3'],
    'B4': ['--dropout', '0.4'],
    'B5': ['--cosine', '--warmup', '3'],
    'B6': ['--smoothing', '0.05', '--dropout', '0.3'],
    'B7': ['--smoothing', '0.05', '--dropout', '0.3', '--cosine', '--warmup', '3'],
}


def one(root, name, flags, seed, smoke, digest, summary):
    device = 'cpu' if smoke else 'cuda'
    options = dict(model='tcn', geometry=True, relations=True, dynamic=False,
                   no_aug=False, alpha=.5, device=device, epochs=40, batch=32,
                   lr=.001, weight_decay=.001, seed=seed, smoke=smoke,
                   smoothing=0., dropout=None, cosine='--cosine' in flags, warmup=0)
    for key, cast in [('smoothing',float), ('dropout',float), ('warmup',int)]:
        if '--'+key in flags:
            options[key] = cast(flags[flags.index('--'+key)+1])
    attempt = 1
    path = root/name
    while path.exists():
        if all((path/f).is_file() for f in ('completed.json','settings.json','best.pt','last.pt','best_val.json')):
            record = json.loads((path/'completed.json').read_bytes())
            args = json.loads((path/'settings.json').read_bytes())
            if record['digest']==digest and all(args.get(k)==v for k,v in options.items()):
                print('Already complete:',path.name,flush=True)
                break
        attempt += 1
        path = root/f'{name}_retry{attempt}'
    else:
        cmd = [sys.executable,'-u','-m','training.train_slovo','--run',str(path),
               '--model','tcn','--geometry','--relations','--alpha','0.5','--epochs','40',
               '--batch','32','--lr','0.001','--device',device,'--seed',str(seed),*flags]
        if smoke:
            cmd.append('--smoke')
        summary[name] = dict(status='running',directory=path.name,seed=seed,flags=flags)
        save(root/'queue.json',summary)
        print('Starting',path.name,*flags,flush=True)
        with (root/(path.name+'.log')).open('w',encoding='utf8') as log:
            with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  env=dict(os.environ,PYTHONIOENCODING='utf-8'),
                                  text=True,encoding='utf8',errors='replace') as child:
                try:
                    for line in child.stdout:
                        log.write(line)
                        log.flush()
                        print(line,end='',flush=True)
                    code=child.wait()
                except KeyboardInterrupt:
                    child.terminate()
                    raise
        if code or not (path/'completed.json').exists():
            summary[name]['status']='failed'
            save(root/'queue.json',summary)
            print('Failed:',path.name,flush=True)
            return None
        record=json.loads((path/'completed.json').read_bytes())
    summary[name]=dict(status='done',directory=path.name,seed=seed,flags=flags,**record)
    save(root/'queue.json',summary)
    return record['best_val']['macro_f1']


def queue(root,smoke):
    digest=hashlib.sha256((DATA/'prepared/config.json').read_bytes()).hexdigest()
    summary={}
    scores={k:one(root,k,flags,SEED,smoke,digest,summary) for k,flags in JOBS.items()}
    if None in scores.values():
        raise SystemExit('B8 postponed. Check failed logs, then rerun the same command.')
    winner=max(scores,key=scores.get)
    print('B8 repeats',winner,flush=True)
    runs=[scores[winner]]
    for seed in (SEED+1,SEED+2):
        runs.append(one(root,f'B8_{winner}_{seed}',JOBS[winner],seed,smoke,digest,summary))
    if None in runs:
        raise SystemExit('B8 incomplete. Rerun the same command.')
    result=dict(smoke=smoke,metric='best validation macro_f1',scores=scores,winner=winner,
                seeds=[SEED,SEED+1,SEED+2],values=runs,mean=statistics.mean(runs),
                sample_sd=statistics.stdev(runs))
    save(root/'summary.json',result)
    print('COMPLETE:',root/'summary.json',result,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--list',action='store_true')
    args=parser.parse_args()
    if args.list:
        for k,flags in JOBS.items():
            print(k,*flags)
        print('B8: repeat best B1-B7 by validation macro F1 with seeds 20261221 and 20261222')
        return
    if not (ROOT/'DATASET.txt').is_file() or (ROOT/'DATASET.txt').read_text().strip()!='v2':
        raise SystemExit('Put run_b.py next to run_overnight.py in Slovo-RTX5070-v2.')
    os.environ.pop('SLOVO_SPLIT',None)
    subprocess.run([sys.executable,'-m','transfer.verify_bundle']+
                   (['--files-only'] if args.smoke else []),cwd=ROOT,check=True)
    runs=DATA/('smoke_runs' if args.smoke else 'runs')
    root=runs/'regularization_b'
    root.mkdir(parents=True,exist_ok=True)
    with (runs/'.queue.lock').open('a+b') as handle:
        try:
            lock_queue(handle)
        except OSError:
            raise SystemExit('Another queue is active.')
        queue(root,args.smoke)


if __name__=='__main__':
    main()
