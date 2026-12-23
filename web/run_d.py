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


def main(architectures=None,series=None):
    series = series or ('E' if architectures else 'D')
    jobs = tuple(architectures) if architectures else JOBS
    p = argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--only',choices=jobs,nargs='+',default=jobs)
    p.add_argument('--check-val',action='store_true')
    p.add_argument('--test',action='store_true')
    if series in ('F','G','H','HT','RT','GT'):
        p.add_argument('--seed',type=int,choices=(20261220,20261221,20261222),default=20261220)
    args = p.parse_args()
    if series in ('F','G','H','HT','RT','GT'):
        FLAGS[FLAGS.index('--seed')+1] = str(args.seed)
        if args.test:
            p.error('Pilot uses validation only')
    if args.test and (args.smoke or args.check_val or len(args.only)!=1):
        p.error('Use --test --only one ID for one frozen model')
    prepared = DATA/'series-d'
    if series in ('F','G','H','HT','RT','GT'):
        prepared = Path(os.environ[f'SLOVO_{series}_STORE']).resolve()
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
    dest = DATA/'runs'/(series+'_smoke' if args.smoke else series)
    if series in ('F','G','H','HT','RT','GT'):
        dest = dest/str(args.seed)
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'.queue.lock').open('a+b') as handle:
        lock_queue(handle)
        summary = dest/'summary.json'
        results = json.loads(summary.read_bytes()) if summary.exists() else {}
        for job in args.only:
            env = dict(os.environ,SLOVO_D="D6" if architectures else job,SLOVO_SPLIT='v2',PYTHONIOENCODING='utf-8')
            env.pop('SLOVO_F',None)
            env.pop('SLOVO_G',None)
            if series=='HT':
                env.pop('SLOVO_SSL_STORE',None)
            env.pop('SLOVO_RT',None)
            extra = b''
            if series=='RT':
                profile=(DATA/'series-rt/profile.json').read_bytes()
                if json.loads(profile)['store']!=hashlib.sha256(raw).hexdigest():
                    raise ValueError('RT requires matching D6 data')
                env.update(SLOVO_RT=job,SLOVO_SSL_STORE=str(prepared))
                extra = profile+job.encode()+b'-v1'
            if series=='GT':
                env.pop('SLOVO_SSL_STORE',None)
                env['SLOVO_G_STORE']=str(prepared)
            if series in ('G','GT'):
                env['SLOVO_G'] = job
                extra = job.encode()
            if series in ('F','H','HT'):
                env['SLOVO_F'] = job
                config = DATA/('series-h' if series=='HT' else 'series-'+series.lower())/'config.json'
                if series in ('H','HT'):
                    env['SLOVO_F_STORE'] = str(prepared)
                    if json.loads(config.read_bytes())['store']!=hashlib.sha256(raw).hexdigest():
                        raise ValueError('H requires the matching E/D frame store')
                extra = config.read_bytes()+job.encode()
            digest = hashlib.sha256(raw+env['SLOVO_D'].encode()+extra).hexdigest()
            path = dest/job
            i = 1
            while path.exists():
                f = path/'completed.json'
                if f.is_file() and (path/'best.pt').is_file() and json.loads(f.read_bytes())['digest']==digest:
                    break
                i += 1
                path = dest/f'{job}_retry{i}'
            check = args.check_val or args.test
            if architectures and path.exists():
                if json.loads((path/'settings.json').read_bytes())['model'] != ('E2' if series=='RT' else job):
                    raise RuntimeError('Architecture mismatch')
            if check and not path.exists():
                raise RuntimeError(f'No completed {job}')
            if check or not path.exists():
                cmd = [sys.executable,'-u','-m','training.evaluate_slovo' if check else 'training.train_slovo',
                       '--run',str(path),'--device',device]
                if not check:
                    flags = FLAGS.copy()
                    if series in ('HT','RT','GT'):
                        flags[flags.index('--epochs')+1] = '80'
                    if architectures:
                        flags[1] = 'E2' if series=='RT' else job
                    if series=='RT':
                        from training.rt_damage import DYNAMIC
                        if job in DYNAMIC:
                            flags.append('--dynamic')
                    if series in ('F','H'):
                        flags.remove('--geometry')
                        flags.remove('--relations')
                    cmd += flags+(['--smoke'] if args.smoke else [])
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
