"""Fixed train-only expansion, outside first 3000 pilot clips. Resume per clip."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from analysis import loss_extended as ext
from analysis.loss_video import ep, MODES, replay

DEST = ep.OUT/'loss-v3'
MODES_ALL = MODES+ext.EXTRA


def schedule():
    rows = json.loads((ep.OUT/'manifest.json').read_bytes())['rows'][3000:]
    rows = [r for r in rows if r['split']=='train' and r['label']!='no_event']
    np.random.default_rng(927).shuffle(rows)
    return [(r['video_id'], MODES_ALL[i%11]) for i,r in enumerate(rows[:6600])]


def process(job,dest=DEST):
    try:
        if job[1] in ext.EXTRA:
            ext.DEST = dest
            ext.replay(job)
        else:
            replay(job,dest)
        return None
    except Exception as exc:
        return [*job,str(exc)]


def run():
    DEST.mkdir(exist_ok=True)
    jobs = schedule()
    jobs += [(u,'clean') for u,_ in jobs[::30]]
    manifest = DEST/'jobs.json'
    if manifest.exists() and json.loads(manifest.read_bytes())!=list(map(list,jobs)):
        raise ValueError('Schedule mismatch')
    manifest.write_text(json.dumps(jobs))
    jobs = [j for j in jobs if not (DEST/f'{j[0]}-{j[1]}.npz').exists()]
    start = time.monotonic()
    errors = []
    with ProcessPoolExecutor(2,initializer=ep.init) as pool:
        for i,error in enumerate(pool.map(process,jobs),1):
            if error:
                errors.append(error)
                (DEST/'errors.json').write_text(json.dumps(errors))
            if i%20==0 or i==len(jobs):
                print(i,len(jobs),len(errors),round(time.monotonic()-start,1),flush=True)
    if errors:
        raise RuntimeError(errors[:3])


if __name__=='__main__':
    run()
