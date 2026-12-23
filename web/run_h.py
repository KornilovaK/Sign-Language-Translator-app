"""Use the existing D/E frame store read-only. Write all outputs locally."""
import os
from pathlib import Path
from run_d import main
from training.series_f import H_MODELS as MODELS

if __name__=='__main__':
    root = Path(__file__).resolve().parent
    if not os.getenv('SLOVO_H_STORE'):
        for folder in (root,root.parent/'Slovo-E',root.parent/'Slovo-D'):
            store = folder/'data/slovo-full-study/series-d'
            if (store/'config.json').is_file():
                os.environ['SLOVO_H_STORE'] = str(store)
                break
        else:
            raise SystemExit('Place Slovo-H beside Slovo-E or Slovo-D, or set SLOVO_H_STORE')
    main(MODELS,series='H')
