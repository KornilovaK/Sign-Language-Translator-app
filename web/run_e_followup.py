"""Replicate E1/E2 on D6 using the original Slovo-E runner and data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from run_overnight import DATA,ROOT,lock_queue,save


FLAGS = ['--model','tcn','--geometry','--relations','--alpha','0.5','--epochs','40',
         '--batch','32','--lr','0.001','--weight-decay','0.001','--smoothing','0.1','--seed','20261220']


def run_queue(architectures, series):
    jobs = tuple(architectures)
    args = argparse.Namespace(smoke='--smoke' in sys.argv, only=jobs)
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
    dest = DATA/'runs'/(series+'_smoke' if args.smoke else series)
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'.queue.lock').open('a+b') as handle:
        lock_queue(handle)
        summary = dest/'summary.json'
        results = json.loads(summary.read_bytes()) if summary.exists() else {}
        for job in args.only:
            env = dict(os.environ,SLOVO_D="D6" if architectures else job,SLOVO_SPLIT='v2',PYTHONIOENCODING='utf-8')
            env.pop('SLOVO_F',None)
            env.pop('SLOVO_G',None)
            digest = hashlib.sha256(raw+b'D6').hexdigest()
            path = dest/job
            i = 1
            while path.exists():
                f = path/'completed.json'
                if f.is_file() and (path/'best.pt').is_file() and json.loads(f.read_bytes())['digest']==digest:
                    break
                i += 1
                path = dest/f'{job}_retry{i}'
            if not path.exists():
                flags = FLAGS.copy()
                flags[1] = job
                cmd = [sys.executable,'-u','-m','training.train_slovo',
                       '--run',str(path),'--device',device,*flags]+(['--smoke'] if args.smoke else [])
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
            settings = json.loads((path/'settings.json').read_bytes())
            if settings['model'] != job or settings['seed'] != int(FLAGS[-1]) or settings['epochs'] != int(FLAGS[FLAGS.index('--epochs')+1]) or settings['smoke'] != args.smoke:
                raise RuntimeError(f'Incompatible settings in {path}')
            result = json.loads((path/'completed.json').read_bytes())
            if result['digest']!=digest:
                raise RuntimeError('Dataset mismatch')
            results[job] = dict(path=path.name,**result)
            save(summary,results)
        print('Complete',summary,flush=True)


FOLLOWUP = {
    'pair1': (20261221, 40, ['E2', 'E1']),
    'pair2': (20261222, 40, ['E2', 'E1']),
    'long': (20261220, 80, ['E2']),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--only', nargs='+', choices=FOLLOWUP, default=list(FOLLOWUP))
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    for key in ('SLOVO_SSL_STORE', 'SLOVO_F', 'SLOVO_G', 'SLOVO_F_STORE'):
        os.environ.pop(key, None)
    for name in args.only:
        seed, epochs, models = FOLLOWUP[name]
        print(f'{name}: seed={seed}, max epochs={epochs}, models={models}', flush=True)
        for flag, value in [('--seed', seed), ('--epochs', epochs)]:
            FLAGS[FLAGS.index(flag) + 1] = str(value)
        # Keep the original runs/E intact.
        sys.argv = [__file__] + (['--smoke'] if args.smoke else [])
        dest = 'E_followup_smoke' if args.smoke else 'E_followup'
        run_queue(models, series=f'{dest}/{name}_{seed}_{epochs}')


if __name__ == '__main__':
    main()
