"""First-frame background templates. Relative orientation only, never infer identity."""
import csv,json
from collections import defaultdict
import cv2
import numpy as np
from analysis.mirror_scan import DATA,ROOT

def features(im):
    x=cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype('float32')/255
    # Discard central signing area. Equal left/right support.
    strip=np.concatenate([x[:,:6],x[:,-6:]],1)
    y=np.concatenate([strip.reshape(-1),x[:4,6:26].reshape(-1)])
    return y

def align(a,b):
    # Several non-collinear matches outside the central body are required.
    orb=cv2.ORB_create(nfeatures=650,edgeThreshold=10,fastThreshold=9)
    def extract(im):
        h,w=im.shape[:2];mask=np.full((h,w),255,np.uint8)
        mask[int(.13*h):,int(.22*w):int(.78*w)]=0
        return orb.detectAndCompute(im,mask)
    ka,da=extract(a);kb,db=extract(b)
    if da is None or db is None or min(len(ka),len(kb))<8:return 0
    pairs=[m for m,n in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2) if m.distance<.75*n.distance]
    if len(pairs)<8:return 0
    x,y=[np.float32(v) for v in ([ka[m.queryIdx].pt for m in pairs],[kb[m.trainIdx].pt for m in pairs])]
    mat,keep=cv2.estimateAffinePartial2D(x,y,ransacReprojThreshold=3)
    if mat is None or mat[0,0]<.65 or mat[0,0]>1.45 or abs(mat[1,0])>.15:return 0
    pts=x[keep.ravel()>0]
    if len(pts)<8 or np.linalg.norm(np.ptp(pts,0))<90:return 0
    return len(pts)

def load(u):return cv2.imread(str(ROOT/'frames'/(u+'.jpg')))

def run():
    import sys
    shard=int(sys.argv[1]) if len(sys.argv)>1 else 0
    total=int(sys.argv[2]) if len(sys.argv)>2 else 1
    cv2.setNumThreads(1)
    groups=defaultdict(list)
    for r in csv.DictReader(open(DATA/'author_annotations.csv'),delimiter='\t'):
        groups[r['user_id']].append(r['attachment_id'])
    result={};relations=[]
    for user,ids in sorted(groups.items(),key=lambda a:-len(a[1]))[shard::total]:
        ids=sorted(ids);seeds=[];reps=[];counts=[]
        bank=np.stack([features(load(u)) for u in ids])
        def distances(a,b):
            return np.sqrt(np.maximum(0,(np.sum(a*a,1)[:,None]+np.sum(b*b,1)[None,:]-2*(a@b.T))/a.shape[1]))
        matrix=distances(bank,bank)
        indices=[]
        for i,u in enumerate(ids):
            if indices:
                d=matrix[i,indices]
                j=int(d.argmin())
            if not seeds or d[j]>.115:
                j=len(seeds);indices.append(i);seeds.append(u);counts.append(0)
            counts[j]+=1
            result[u]=[user,seeds[j],float(matrix[i,indices[j]])]
        print('templates',user[:8],len(seeds),flush=True)
        rev=np.stack([features(load(u)[:,::-1]) for u in seeds])
        reverse=distances(rev,bank[indices])
        for j,u in enumerate(seeds):
            if not j:continue
            im=load(u)
            direct=matrix[indices[j],indices[:j]]
            dist=reverse[j,:j]
            for k in np.argsort(dist)[:3]:
                if dist[k]>.24 or dist[k]+.022>direct[k]:continue
                other=load(seeds[k])
                n=align(im[:,::-1],other)
                if n>=8:
                    forward=align(im,other)
                    if n>=2*forward+6:
                        relations.append([u,seeds[k],n,forward,float(dist[k]),float(direct[k])]);break
        print(user[:8],len(ids),len(seeds),len(relations),flush=True)
    (ROOT/f'scenes_{shard}.json').write_text(json.dumps(result))
    (ROOT/f'relative_{shard}.json').write_text(json.dumps(relations))
if __name__=='__main__':run()
