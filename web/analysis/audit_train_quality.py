"""Read-only training quality screening. See analysis/README.md for interpretation."""
import json, hashlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from preprocessing.slovo_data import DATA

P=DATA/'balanced-v2/prepared'
OUT=DATA/'quality-v2'
FLAGS=['empty','sparse','active','side','swap','pose','finger']
norm=lambda x:np.linalg.norm(x,axis=-1)


def inspect(h,p,m,aspect):
    n=len(h)
    h=h[...,:2]*[aspect,1]
    p=p[...,:2]*[aspect,1]
    span=norm(p[:,11]-p[:,12])
    good=m[:,2]&(span>=.05)
    unit=span.clip(.05)
    visible=m[:,:2]
    hand=h[:,:,0]
    wrist=p[:,15:17]
    arm=norm(wrist-p[:,13:15])/unit[:,None]
    valid=good[:,None]&(arm>.07)&(arm<1.5)
    d=norm(hand[:,:,None]-wrist[:,None])/unit[:,None,None]
    dist=np.where(visible[:,:,None],d,np.inf).min(1)
    # Elevated wrist without a matching hand, relative to shoulder centre.
    rel=(wrist-p[:,11:13].mean(1)[:,None])/unit[:,None,None]
    elevated=valid&(rel[:,:,1]<.30)&(rel[:,:,1]>-1.7)&(abs(rel[:,:,0])<1.6)
    missed=elevated&(dist>.32)
    active=False
    for j in range(2):
        q=missed[:,j]
        if q.sum()>=max(6,.35*n):
            extent=norm(np.ptp(np.percentile(rel[q,j],[10,90],axis=0),axis=0))
            # Compact stationary signs near face also warrant review.
            if extent>.20 or np.median(rel[q,j,1])<-.15:active=True
    # Vote only if competing wrist is well separated.
    votes=(d.min(2)<.22)&(abs(d[:,:,0]-d[:,:,1])>.15)&visible&good[:,None]
    nearest=d.argmin(2)
    votes &= np.take_along_axis(valid,nearest,axis=1)
    wrong=votes&(nearest!=np.arange(2))
    side=bool(np.any((votes.sum(0)>=max(8,.5*n))&(wrong.sum(0)>=.90*votes.sum(0))))
    mismatch=visible&valid.all(1)[:,None]&(d.min(2)>.32)
    pose=mismatch.any(1).sum()>=max(6,.30*n)
    # Abrupt two-slot exchange, or a single continuous trajectory changing slots.
    pair=visible[:-1,:,None]&visible[1:,None,:]
    delta=norm(hand[:-1,:,None]-hand[1:,None,:])/unit[1:,None,None]
    straight=delta[:,0,0]+delta[:,1,1]
    cross=delta[:,0,1]+delta[:,1,0]
    paired=pair.all((1,2))&(straight>.45)&(cross<.35*straight)
    single=(visible.sum(1)==1)
    switch=single[:-1]&single[1:]&(visible[1:,0]!=visible[:-1,0])&((delta*pair).sum((1,2))<.18)
    swaps=(paired|switch)&good[:-1]&good[1:]
    # Isolated, reversible jumps relative to a stable palm.
    shape=h-hand[:,:,None]
    size=norm(shape[:,:,9])
    valid_size=(size>.035*unit[:,None])&visible&good[:,None]
    s=np.maximum(size[1:-1],.001)
    prev=norm(shape[1:-1]-shape[:-2])/s[:,:,None]
    post=norm(shape[1:-1]-shape[2:])/s[:,:,None]
    back=norm(shape[:-2]-shape[2:])/s[:,:,None]
    jump=(np.minimum(prev,post)>.85)&(back<.32)
    stable=(np.maximum(prev,post)[:,:,[5,9,13,17]].max(2)<.45)
    spike=jump.any(2)&stable&valid_size[1:-1]&valid_size[:-2]&valid_size[2:]
    # An uninterrupted Pose chain supports an exchange if its matching slot changes.
    confirmed=np.zeros(len(swaps),bool)
    for j in (0,1):
        for k in (0,1):
            confirmed |= (swaps & votes[:-1,j] & votes[1:,1-j] &
                          (nearest[:-1,j]==k) & (nearest[1:,1-j]==k) &
                          (norm(rel[:-1,k]-rel[1:,k])<.18))
    count=visible.any(1).sum()
    flags=[count==0,0<count<.25*n,active,side,swaps.any(),pose,spike.any()]
    return dict(supported_swaps=(np.flatnonzero(confirmed)+1).tolist(),
                dual_swaps=int((paired&swaps).sum()),single_swaps=int((switch&swaps).sum()),flags=[k for k,v in zip(FLAGS,flags) if v],frames=n,visible=int(count),
                elevated_unmatched=missed.sum(0).tolist(),opposite=wrong.sum(0).tolist(),
                votes=votes.sum(0).tolist(),jump_frames=(np.flatnonzero(spike.any(1))+1).tolist(),
                swap_frames=(np.flatnonzero(swaps)+1).tolist(),far_frames=int(mismatch.any(1).sum()),
                pose_frames=int(good.sum()))


def main():
    OUT.mkdir(exist_ok=True)
    train=json.loads((P/'train.json').read_bytes())
    rows={r['video_id']:r for r in train}
    assert len(train)==len(rows)==14998
    found={}
    files={p.stem for p in DATA.parent.rglob('*.mp4')}
    for path in sorted((DATA/'features').glob('*/*.npz')):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads(path.with_suffix('.json').read_bytes())['sha256']
        with np.load(path) as z:
            h=np.stack([z['h0'],z['h1']],axis=1)
            pose,m=z['pose'],z['masks'].astype(bool)
            offsets=z['offsets']
            for uid,a,b,w,ht in zip(z['video_id'].tolist(),offsets,offsets[1:],z['width'],z['height']):
                if uid not in rows:continue
                assert uid not in found and b-a==rows[uid]['frames']
                r=inspect(h[a:b],pose[a:b],m[a:b],w/ht)
                assert r['visible']==rows[uid]['hand_frames']
                found[uid]={**rows[uid],**r,"local_video":uid in files}
    assert found.keys()==rows.keys()
    (OUT/'clips.json').write_text(json.dumps(list(found.values()),ensure_ascii=False),encoding='utf8')
    for bg in (False,True):
        records=[r for r in found.values() if (r['label']=='no_event')==bg]
        cases=[r for r in records if r['flags']]
        print(bg,len(records),len(cases),Counter(f for r in cases for f in r['flags']),Counter(len(r['flags']) for r in cases))
        print(Counter(tuple(r['flags']) for r in cases).most_common(15))
        print('local',sum(r['local_video'] for r in cases),'no pose',sum(not r['pose_frames'] for r in records))
        print('examples',[(r['label'],r['flags']) for r in records if r['video_id'].startswith(('07ebf5','446d1b'))])
if __name__=='__main__':main()
