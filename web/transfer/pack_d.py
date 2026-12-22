"""Standalone local transfer bundle. Excludes video, runs, and training-time CatBoost."""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT/'data/slovo-full-study/series-d'


def pack(target):
    files = ['run_d.py','run_overnight.py']
    for module,names in {'training':'series_d series_e variants train_slovo slovo_runtime evaluate_slovo compare_d',
                         'architectures':'slovo_models cnn stgcn temporal_pool',
                         'preprocessing':'slovo_data full_slovo_features'}.items():
        files += [f'{module}/{name}.py' for name in ['__init__',*names.split()]]
    files += [p.relative_to(ROOT).as_posix() for p in STORE.iterdir() if p.is_file()]
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as out:
        for name in files:
            out.write(ROOT/name,'Slovo-D/'+name)
        out.write(ROOT.parent/'LICENSE','Slovo-D/LICENSE')
        out.write(ROOT/'docs/SERIES_D.md','Slovo-D/README.md')
    with zipfile.ZipFile(target) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(bad)
        print(len(archive.namelist()),target.stat().st_size)


if __name__=='__main__':
    pack(Path(sys.argv[1]))
