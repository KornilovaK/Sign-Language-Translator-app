"""Build an allowlisted offline submission. Run from web with python -m signscope.build_demo WHEELS OUTPUT.zip."""
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile
from signscope.app import demo

WEB = Path(__file__).resolve().parents[1]


def build(wheels, output):
    files = ['signscope/'+k for k in ('app.py','index.html','review.py','review.html','recovery.html','tracking.py','video.py','test_app.py','__init__.py')]
    files += ['analysis/__init__.py','analysis/audit_train_quality.py','preprocessing/__init__.py',
              'preprocessing/slovo_data.py','preprocessing/full_slovo_features.py']
    with ZipFile(output, 'w', ZIP_DEFLATED) as z:
        def add(path, name):
            z.write(path, 'SignScope/'+name)
        for name in files:
            add(WEB/name, name)
        for name in ['start.py','start.cmd','README.txt','CODE.md','requirements.txt']:
            add(WEB/'signscope/demo'/name,name)
        add(WEB.parent/'LICENSE','LICENSE')
        for f in sorted(wheels.glob('*.whl')):
            add(f,'wheels/'+f.name)
        for k in ('clean','swap','gap','jump'):
            z.writestr('SignScope/examples/'+k+'.json', json.dumps(demo(k)))
        z.writestr('SignScope/errors/missing-hands.json', '{}')


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
