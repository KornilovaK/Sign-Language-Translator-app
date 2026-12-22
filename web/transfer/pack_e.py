"""Standalone E transfer. Include only the frozen D arrays and runtime."""
import sys
import zipfile
from pathlib import Path
from transfer.pack_d import ROOT, STORE


def pack(target):
    files = ['run_e.py','run_d.py','run_overnight.py']
    modules = {'training':'series_d series_e variants train_slovo slovo_runtime evaluate_slovo',
               'architectures':'slovo_models cnn stgcn temporal_pool skeleton_candidates graph_candidates',
               'preprocessing':'slovo_data full_slovo_features'}
    for package,names in modules.items():
        files.extend(f'{package}/{name}.py' for name in ['__init__',*names.split()])
    files.extend(p.relative_to(ROOT).as_posix() for p in STORE.iterdir() if p.is_file())
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as out:
        for name in files:
            out.write(ROOT/name,'Slovo-E/'+name)
        out.write(ROOT.parent/'LICENSE','Slovo-E/LICENSE')
        out.write(ROOT/'docs/SERIES_E.md','Slovo-E/README.md')
    with zipfile.ZipFile(target) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(bad)
        print(len(archive.namelist()),target.stat().st_size)


if __name__=='__main__':
    pack(Path(sys.argv[1]))
