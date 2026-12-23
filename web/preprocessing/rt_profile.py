"""Estimate internal visibility gaps on train only. These are proxies, not labels."""
import hashlib
import json
import numpy as np
from run_overnight import DATA, save


def profile(store):
    rows=json.loads((store/'train.json').read_bytes())
    flags=np.load(store/'train_flags.npy',mmap_mode='r')
    offsets=np.load(store/'train_offsets.npy')
    hist=np.zeros((2,16),int)
    for i,row in enumerate(rows):
        if row['label']=='no_event':
            continue
        visible=flags[offsets[i]:offsets[i+1],:2]>0
        for k,mask in enumerate([visible.sum(1)==1,~visible.any(1)]):
            edges=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
            for a,b in edges:
                if not a or b==len(mask):
                    continue
                if k==0 and not (visible[a-1].all() and visible[b].all() and
                                 (visible[a:b]==visible[a]).all()):
                    continue
                hist[k,min(b-a,16)-1]+=1
    return dict(store=hashlib.sha256((store/'config.json').read_bytes()).hexdigest(),
                one=hist[0].tolist(),empty=hist[1].tolist())

if __name__=='__main__':
    p=profile(DATA/'series-d')
    print(p)
    (DATA/'series-rt').mkdir(exist_ok=True)
    save(DATA/'series-rt/profile.json',p)
