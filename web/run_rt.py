"""Standalone robustness queue. Use a sibling Slovo-E or set SLOVO_RT_STORE."""
import os
from pathlib import Path
from run_d import main
from training.rt_damage import ARMS

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    if not os.getenv('SLOVO_RT_STORE'):
        for base in (root,root.parent/'Slovo-E',root.parent/'Slovo-D'):
            store=base/'data/slovo-full-study/series-d'
            if (store/'config.json').is_file():
                os.environ['SLOVO_RT_STORE']=str(store)
                break
        else:
            raise SystemExit('Place Slovo-RT beside Slovo-E or set SLOVO_RT_STORE')
    main(ARMS,series='RT')
