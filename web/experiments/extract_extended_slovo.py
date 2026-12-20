"""Extract MediaPipe world coordinates for the extended Slovo manifest locally."""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/slovo-extended';OLD=ROOT/'data/slovo-experiment'
rows=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))['samples']
dest=DATA/'features';dest.mkdir(exist_ok=True)
report=[]
for n,r in enumerate(rows,1):
    name=r['video_id']; target=dest/f'{name}.npz'; video=DATA/'videos'/f'{name}.mp4'
    if not target.exists():
        for old in (OLD/'features'/f'{name}.npz',OLD/'fresh-test'/f'{name}-world.npz'):
            if old.exists():shutil.copyfile(old,target);break
    if not target.exists() and video.exists():
        result=subprocess.run([sys.executable,'-m','experiments.benchmark_world',str(video),'--out',str(target),'--mirror'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if result.returncode:report.append({'video_id':name,'status':'extraction_failed'});continue
    if not target.exists():report.append({'video_id':name,'status':'missing_video'});continue
    try:
        with np.load(target,allow_pickle=False) as d:
            if not bool(d['mirrored']):raise ValueError('not mirrored')
            xyz=d['world_xyz']; present=d['present']; valid=int(present.any(axis=1).sum())
            if xyz.shape[1:]!=(2,21,3) or present.shape!=(len(xyz),2):raise ValueError('bad shapes')
        report.append({'video_id':name,'label':r['label'],'split':r['split'],'frames':len(xyz),'detected_frames':valid,'eligible_20':valid>=20,'status':'ok'})
    except Exception as e:report.append({'video_id':name,'status':f'invalid: {e}'})
    if n%20==0 or n==len(rows):print('processed',n,'/',len(rows),flush=True)
(DATA/'extraction-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print('ok',sum(r['status']=='ok' for r in report),'eligible20',sum(r.get('eligible_20',False) for r in report),'errors',sum(r['status']!='ok' for r in report),flush=True)
