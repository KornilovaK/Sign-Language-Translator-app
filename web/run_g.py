"""Use the existing D/E frame store read-only. Write all outputs locally."""
import os
from pathlib import Path
from run_d import main
from architectures.multitask import MODELS

if __name__=='__main__':
    root = Path(__file__).resolve().parent
    if not os.getenv('SLOVO_G_STORE'):
        for folder in (root,root.parent/'Slovo-E',root.parent/'Slovo-D'):
            store = folder/'data/slovo-full-study/series-d'
            if (store/'config.json').is_file():
                os.environ['SLOVO_G_STORE'] = str(store)
                break
        else:
            raise SystemExit('Place Slovo-G beside Slovo-E or Slovo-D, or set SLOVO_G_STORE')
    main(MODELS,series='G')
