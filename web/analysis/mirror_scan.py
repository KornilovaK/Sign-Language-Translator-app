"""Local first-frame scene audit of Slovo. No changes to training files."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile
from zipfile import ZipFile
import cv2
import numpy as np
from preprocessing.slovo_data import DATA

ROOT=DATA/'mirror-audit'
ARCHIVE=DATA.parent/'slovo-hd/slovo.zip'


def init():
    global z,tmp
    cv2.setNumThreads(1)
    z=ZipFile(ARCHIVE)
    tmp=tempfile.NamedTemporaryFile(suffix='.mp4')


def scan(key):
    uid=Path(key).stem
    path=ROOT/'frames'/(uid+'.jpg')
    if path.exists():return 1
    tmp.seek(0);tmp.truncate();tmp.write(z.read(key));tmp.flush()
    cap=cv2.VideoCapture(tmp.name,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    ok,im=cap.read();cap.release()
    if not ok:return 0
    h,w=im.shape[:2]
    scale=min(1,480/max(h,w))
    small=cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_LINEAR)
    return int(cv2.imwrite(str(path),small,[cv2.IMWRITE_JPEG_QUALITY,92]))


if __name__=='__main__':
    (ROOT/'frames').mkdir(parents=True,exist_ok=True)
    with ZipFile(ARCHIVE) as z:
        keys=[k for k in z.namelist() if k.endswith('.mp4')]
    with ProcessPoolExecutor(max_workers=6,initializer=init) as pool:
        count=0
        for i,ok in enumerate(pool.map(scan,keys,chunksize=16),1):
            count+=ok
            if i%500==0 or i==len(keys):print(i,count,flush=True)
