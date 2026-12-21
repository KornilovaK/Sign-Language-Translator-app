"""Screen first frames for text in both directions; output only candidates for manual review."""
from analysis.mirror_scan import ROOT
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2,json,os
from PIL import Image
from tesserocr import PyTessBaseAPI,PSM,RIL

def init():
    global api
    cv2.setNumThreads(1)
    api=PyTessBaseAPI(path=os.environ['TESSDATA_PREFIX'],lang='eng+rus',psm=PSM.SPARSE_TEXT)

def scan(f):
    im=cv2.imread(str(f),0)
    h,w=im.shape
    # Propose horizontal text lines with at least four similarly sized components.
    regions=[]
    for a in (im,255-im):
        bw=cv2.adaptiveThreshold(a,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,17,12)
        boxes=cv2.connectedComponentsWithStats(bw)[2][1:]
        boxes=boxes[(boxes[:,3]>=7)&(boxes[:,3]<=58)&(boxes[:,2]>=2)&(boxes[:,2]<boxes[:,3]*1.5)&(boxes[:,4]>10)]
        for x,y,b,t,_ in boxes:
            line=boxes[(abs(boxes[:,1]-y)<t*.22)&(abs(boxes[:,3]-t)<t*.3)&(abs(boxes[:,0]-x)<t*6)]
            if len(line)<4:continue
            l=int(line[:,0].min());r=int((line[:,0]+line[:,2]).max())
            if r-l<t*2:continue
            regions.append((len(line)*t,max(0,l-6),max(0,y-5),min(w,r+6),min(h,y+t+5)))
    if not regions:return [f.stem,0,[]]
    candidates=[]
    for score,l,y,r,b in sorted(regions,reverse=True):
        if any(abs(y-other[0])<8 for other in candidates):continue
        candidates.append((y,cv2.resize(im[y:b,l:r],None,fx=2,fy=2)))
        if len(candidates)==3:break
    words=[]
    for y,crop in candidates:
        for flip in (0,1):
            api.SetImage(Image.fromarray(crop[:,::-1] if flip else crop))
            api.Recognize()
            it=api.GetIterator()
            if not it:continue
            while True:
                try:
                    word=it.GetUTF8Text(RIL.WORD) or ''
                    conf=it.Confidence(RIL.WORD)
                    if conf>=75 and sum(c.isalpha() for c in word)>=4:
                        words.append([flip,round(conf),word,int(y)])
                except RuntimeError:pass
                if not it.Next(RIL.WORD):break
    return [f.stem,len(candidates),words]

if __name__=='__main__':
    import time
    dest=ROOT/'text.jsonl'
    done={json.loads(line)[0] for line in dest.read_text().splitlines()} if dest.exists() else set()
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool, (ROOT/'text.jsonl').open('a') as out:
        while len(done)<20400:
            files=[p for p in (ROOT/'frames').glob('*.jpg') if p.stem not in done and time.time()-p.stat().st_mtime>1]
            if not files:time.sleep(2);continue
            for row in pool.map(scan,files,chunksize=20):
                print(json.dumps(row,ensure_ascii=False),file=out)
                done.add(row[0])
                if len(done)%500==0:out.flush();print(len(done),flush=True)
