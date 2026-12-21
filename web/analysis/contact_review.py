"""Render anonymized inspection indices and local overlays, excluding method names."""
import json
import cv2
import numpy as np
from analysis.contact_score import D

def draw(u,k,t,idx):
    im=cv2.imread(str(D/(u+'.jpg')))
    h,w=im.shape[:2]
    with np.load(D/(u+'.pairs.npz')) as z:points=z[k]*[w,h]
    with np.load(D/(u+'.input.npz')) as z:p=z['p'][t,:,:2]*[w,h]
    center=points.reshape(-1,2).mean(0)
    rad=int(max(np.max(abs(points-center))*1.22,np.linalg.norm(p[11]-p[12])*.43,35))
    x,y=np.round(center).astype(int)
    canvas=np.zeros((rad*2,rad*2,3),np.uint8)
    x0,y0=max(0,x-rad),max(0,y-rad)
    piece=im[y0:y+rad,x0:x+rad]
    left,top=x0-x+rad,y0-y+rad
    canvas[top:top+len(piece),left:left+piece.shape[1]]=piece
    img=cv2.resize(canvas,(176,176))
    overlay=img.copy()
    for pts,col in zip(points,[(0,248,255),(255,145,0)]):
        xy=np.round((pts-[x-rad,y-rad])*88/rad).astype(np.int32)
        for j in range(1,21,4):
            cv2.polylines(overlay,[xy[[0,j,j+1,j+2,j+3]]],False,col,1,cv2.LINE_AA)
        for pt in xy:cv2.circle(overlay,pt,2,col,-1)
    cv2.putText(img,str(idx),(2,18),0,.55,(0,255,255),2)
    return np.hstack([img,overlay])


def render(rows,dest):
    rng=np.random.default_rng(707)
    cases=[]
    for group,key,n in [('loss','ensemble',300),('loss','split',18),('loss','interp',18),('single','ensemble',60)]:
        pool=[(r['uid'],key,r['frame']) for r in rows if r['group']==group and key in r['methods']]
        cases.extend(pool[i] for i in rng.choice(len(pool),min(n,len(pool)),replace=False))
    rng.shuffle(cases)
    (dest/'index.json').write_text(json.dumps(cases))
    print(len(cases))
    for start in range(0,len(cases),18):
        pics=[draw(*v,j) for j,v in enumerate(cases[start:start+18],start)]
        while len(pics)%3:pics.append(np.zeros_like(pics[0]))
        cv2.imwrite(str(dest/f'page{start//18}.jpg'),np.vstack([np.hstack(pics[i:i+3]) for i in range(0,len(pics),3)]))


if __name__=='__main__':
    render(json.loads((D/'scores.json').read_bytes()),D)
