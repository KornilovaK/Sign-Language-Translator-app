"""Small H bundle using the untouched frame store of E or D."""
import sys
import zipfile
from pathlib import Path
from transfer.pack_d import ROOT


def pack(target):
    files = ['run_ht.py','run_d.py','run_overnight.py']
    modules = {'training':'series_d series_e series_f variants train_slovo slovo_runtime evaluate_slovo compare_f',
               'architectures':'slovo_models cnn stgcn temporal_pool skeleton_candidates confidence_transformer',
               'preprocessing':'slovo_data full_slovo_features'}
    for package,names in modules.items():
        files.extend(f'{package}/{name}.py' for name in ['__init__',*names.split()])
    files.extend('data/slovo-full-study/series-h/'+name for name in ('train.npz','val.npz','config.json'))
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as out:
        for name in files:
            out.write(ROOT/name,'Slovo-HT/'+name)
        out.write(ROOT.parent/'LICENSE','Slovo-HT/LICENSE')
        out.write(ROOT/'docs/SERIES_HT.md','Slovo-HT/README.md')
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None


if __name__=='__main__':
    pack(Path(sys.argv[1]))
