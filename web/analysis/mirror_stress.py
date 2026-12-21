"""Paired injection tests with missing and conflicting Pose, not accuracy on real videos."""
from analysis.mirror_hands import stats,ROOT,DATA
from signscope.tracking import track
import numpy as np,json
from collections import defaultdict
def run():
 rng=np.random.default_rng(6173)
 eligible=[r['uid'] for r in map(json.loads,open(ROOT/'all-hands.jsonl')) if 'bench' in r]
 selected=set(rng.choice(sorted(eligible),1000,replace=False))
 out=defaultdict(list)
 for f in sorted((DATA/'features').glob('*/*.npz')):
  with np.load(f) as z:
   if not selected.intersection(z['video_id'].tolist()):continue
   x={k:z[k] for k in z.files}
  for i,u in enumerate(x['video_id'].tolist()):
   if u not in selected:continue
   l,r=x['offsets'][i:i+2];h=np.stack([x['h0'][l:r],x['h1'][l:r]],1)
   m=x['masks'][l:r].astype(bool);p=x['pose'][l:r];a=float(x['width'][i]/x['height'][i])
   _,_,v,near=stats(h,p,m,a)
   ok=(v==m[:,:2]).all(1)&(~v|(near==[0,1])).all(1);s=m[:,0].astype(int)+2*m[:,1]
   t=max((b for b in np.split(np.arange(len(m)),np.flatnonzero(np.diff(s*ok))+1) if ok[b[0]] and s[b[0]]),key=len)
   n=len(t);b=n//2-3;fault=np.zeros(n,bool);fault[b:b+6]=1
   for mode in ['clean','pose_gap','pose_wrong','pose_absent','both_gap']:
    q=p[t].copy();mask=m[t].copy()
    if mode=='pose_gap':mask[fault,2]=0
    if mode=='pose_absent':mask[:,2]=0
    if mode=='pose_wrong':q[fault,13:17]=q[fault][:,[14,13,16,15]]
    if mode=='both_gap':mask[[b-1,b+6],:]=0;mask[fault,2]=0
    base=track(h[t],q,mask,a)
    hh=h[t].copy();hh[fault]=hh[fault,::-1];mask[fault,:2]=mask[fault,:2][:,::-1]
    pred=track(hh,q,mask,a)
    out[mode].append([int(base.any()),int(np.array_equal(fault,pred)),int((pred&fault).sum()),int((pred&~fault).sum())])
 print({k:[len(v),*np.sum(v,axis=0).tolist()] for k,v in out.items()})
if __name__=='__main__':run()
