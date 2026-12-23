"""Independent pretraining and paired downstream runs. Validation only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from run_overnight import ROOT,DATA,lock_queue,save
from run_d import FLAGS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--seed',type=int,default=20261220)
    p.add_argument('--modes',nargs='+',choices=['mixed','span','hand'],default=['mixed'])
    args = p.parse_args()
    stores = [root/'data/slovo-full-study/series-d' for root in (ROOT,ROOT.parent/'Slovo-E',ROOT.parent/'Slovo-D')]
    if os.getenv('SLOVO_SSL_STORE'):
        stores.insert(0,Path(os.environ['SLOVO_SSL_STORE']))
    store = next((d.resolve() for d in stores if (d/'config.json').is_file()),None)
    if store is None:
        p.error('Place Slovo-SSL beside Slovo-E or Slovo-D')
    env = dict(os.environ,SLOVO_D='D6',SLOVO_SPLIT='v2',SLOVO_SSL_STORE=str(store),PYTHONIOENCODING='utf-8')
    for key in ('SLOVO_F','SLOVO_G'):
        env.pop(key,None)
    dest = DATA/'runs'/('SSL_pilot' if args.pilot else 'SSL')/str(args.seed)
    dest.mkdir(parents=True,exist_ok=True)
    flags = FLAGS.copy()
    flags[-1] = str(args.seed)
    def run(module,options):
        subprocess.run([sys.executable,'-u','-m','training.'+module,*options],cwd=ROOT,env=env,check=True)
    with (dest/'.queue.lock').open('a+b') as handle:
        lock_queue(handle)
        results = {}
        for mode in ['scratch',*args.modes]:
            init = []
            if mode!='scratch':
                path = dest/mode/'encoder.pt'
                if not path.exists():
                    run('pretrain_ssl',['--mode',mode,'--seed',str(args.seed)]+
                        (['--pilot','--epochs','1'] if args.pilot else []))
                init = ['--init-encoder',str(path)]
            target = dest/('ft_'+mode)
            retry = 1
            while target.exists() and not ((target/'completed.json').exists() and (target/'best.pt').exists()):
                retry += 1
                target = dest/f'ft_{mode}_retry{retry}'
            if not target.exists():
                run('train_slovo',flags+init+['--run',str(target),'--device','cpu' if args.pilot else 'cuda']+
                    (['--smoke'] if args.pilot else []))
            r = json.loads((target/'completed.json').read_bytes())
            results[mode] = dict(path=target.name,**r)
            if r['digest']!=results['scratch']['digest']:
                raise ValueError('Data mismatch')
            gain = 100*(r['best_val']['macro_f1']-results['scratch']['best_val']['macro_f1'])
            results[mode]['delta_pp'] = gain
            print(mode,'delta val Macro F1 (pp)',gain,flush=True)
            save(dest/'summary.json',results)


if __name__=='__main__':
    main()
