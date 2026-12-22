"""Isolated v2 D-series queue. No automatic test evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from run_overnight import DATA,ROOT,lock_queue,save
from training.series_d import JOBS

FLAGS = ['--model','tcn','--geometry','--relations','--alpha','0.5','--epochs','40',
         '--batch','32','--lr','0.001','--weight-decay','0.001','--smoothing','0.1','--seed','20261220']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--only',choices=JOBS,nargs='+',default=JOBS)
    p.add_argument('--check-val',action='store_true')
    p.add_argument('--test',action='store_true')
    args = p.parse_args()
    if args.test and (args.smoke or args.check_val or len(args.only)!=1):
        p.error('Use --test --only Dn for one frozen model')
    prepared = DATA/'series-d'
    raw = (prepared/'config.json').read_bytes()
    cfg = json.loads(raw)
    assert cfg['series']=='D-v1'
    for name,expected in cfg['hashes'].items():
        with (prepared/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                raise ValueError(name)
    device = 'cpu' if args.smoke else 'cuda'
    if not args.smoke:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        print(torch.cuda.get_device_name(),flush=True)
    dest = DATA/'runs'/('D_smoke' if args.smoke else 'D')
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'.queue.lock').open('a+b') as handle:
        lock_queue(handle)
        summary = dest/'summary.json'
        results = json.loads(summary.read_bytes()) if summary.exists() else {}
        for job in args.only:
            env = dict(os.environ,SLOVO_D=job,SLOVO_SPLIT='v2',PYTHONIOENCODING='utf-8')
            digest = hashlib.sha256(raw+job.encode()).hexdigest()
            path = dest/job
            i = 1
            while path.exists():
                f = path/'completed.json'
                if f.is_file() and (path/'best.pt').is_file() and json.loads(f.read_bytes())['digest']==digest:
                    break
                i += 1
                path = dest/f'{job}_retry{i}'
            check = args.check_val or args.test
            if check and not path.exists():
                raise RuntimeError(f'No completed {job}')
            if check or not path.exists():
                cmd = [sys.executable,'-u','-m','training.evaluate_slovo' if check else 'training.train_slovo',
                       '--run',str(path),'--device',device]
                if not check:
                    cmd += FLAGS+(['--smoke'] if args.smoke else [])
                elif args.check_val:
                    cmd += ['--check-val']
                print('Starting',path.name,flush=True)
                with (dest/(path.name+'.log')).open('a',encoding='utf8') as log:
                    with subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT,text=True,encoding='utf8') as proc:
                        for line in proc.stdout:
                            print(line,end='',flush=True)
                            log.write(line)
                            log.flush()
                        if proc.wait():
                            raise SystemExit(f'Failed {job}. See {log.name}')
            else:
                print('Already complete',job,flush=True)
            result = json.loads((path/'completed.json').read_bytes())
            if result['digest']!=digest:
                raise RuntimeError('Dataset mismatch')
            results[job] = dict(path=path.name,**result)
            save(summary,results)
        print('Complete',summary,flush=True)


if __name__=='__main__':
    main()
