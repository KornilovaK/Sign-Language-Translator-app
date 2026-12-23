"""Replay unused train clips outside the six-ID balanced cohort."""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
from analysis.video_expand import DEST, MODES_ALL, process, schedule, ep

RARE = DEST/'rare'


def plan():
    rows = json.loads((ep.OUT/'manifest.json').read_bytes())['rows'][3000:]
    with np.load(ep.OUT/'learn-xyz-v1/selective/partial_balanced.npz') as d:
        major = set(d['signer'])
    used = set(dict(schedule()))
    groups = defaultdict(list)
    for r in rows:
        if (r['split']=='train' and r['label']!='no_event' and
                r['signer'] not in major and r['video_id'] not in used):
            groups[r['signer']].append(r['video_id'])
    rng = np.random.default_rng(1024)
    jobs = []
    for s,clips in sorted(groups.items()):
        rng.shuffle(clips)
        modes = rng.permutation(MODES_ALL)
        jobs.extend((u,str(modes[i%len(modes)])) for i,u in enumerate(clips))
    rng.shuffle(jobs)
    assert len(dict(jobs))==len(jobs) and not used.intersection(dict(jobs))
    print(len(groups),'IDs',len(jobs),'videos',flush=True)
    return jobs


if __name__=='__main__':
    RARE.mkdir(exist_ok=True)
    jobs = plan()
    (RARE/'jobs.json').write_text(json.dumps(jobs))
    todo = [(u,m) for u,m in jobs if not (RARE/f'{u}-{m}.npz').exists()]
    if todo:
        with ProcessPoolExecutor(1,initializer=ep.init) as pool:
            for i,error in enumerate(pool.map(partial(process,dest=RARE),todo),1):
                if error:
                    raise RuntimeError(error)
                if i%10==0:
                    print(i,len(todo),flush=True)
    from analysis.expanded_controls import collect
    collect(extra=jobs,tag='rare',folder=RARE)
    from analysis.palm_motion import run
    run('rare')
