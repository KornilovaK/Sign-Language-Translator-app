"""Local SignScope viewer. Uploaded data lives only in the request."""
from pathlib import Path
import json
import subprocess
from .tracking import track
from .video import available, video_path, timestamps
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from analysis.audit_train_quality import DATA, OUT, inspect

app=FastAPI(title='SignScope')
HERE=Path(__file__).parent
ATLAS=DATA/'variation-atlas/index.html'
MAX=8*1024*1024


def arrays(obj):
    if not isinstance(obj,dict):raise ValueError('Нужен объект JSON.')
    fields={}
    for key,dims in [('hands',(2,21,3)),('pose',(33,3)),('masks',(3,))]:
        if key not in obj:raise ValueError('Нет поля '+key)
        a=np.asarray(obj[key])
        if a.ndim!=len(dims)+1 or a.shape[1:]!=dims or not 3<=len(a)<=3000:
            raise ValueError(f'{key} — ожидается от 3 до 3000 кадров формы {dims}')
        if a.dtype.kind not in 'iufb' or not np.isfinite(a).all() or np.abs(a.astype(float)).max()>100:
            raise ValueError('Проверьте числовые значения поля '+key)
        fields[key]=a
    h,p,m=fields.values()
    if not len(h)==len(p)==len(m):raise ValueError('Число кадров в полях должно совпадать.')
    if not np.isin(m,[0,1]).all():raise ValueError('Маски должны содержать только 0 и 1.')
    aspect=obj.get('aspect')
    if type(aspect) not in (int,float) or not .1<=aspect<=10:
        raise ValueError('Укажите aspect — отношение ширины к высоте от 0,1 до 10.')
    return h,p,m.astype(bool),aspect


def analyze(obj):
    h,p,m,aspect=arrays(obj)
    r=inspect(h,p,m,aspect)
    flips=track(h,p,m,aspect)
    fixed=h.copy()
    masks=m.copy()
    fixed[flips]=h[flips,::-1]
    masks[flips,:2]=m[flips,:2][:,::-1]
    after=inspect(fixed,p,masks,aspect)
    stable=np.where(masks[:,:2].sum(1)==1,masks[:,:2].argmax(1),-1)
    r.update(flips=flips.tolist(),corrected_frames=np.flatnonzero(flips).tolist(),
             after_swaps=after['swap_frames'])
    event=[]
    for key in ['swap_frames','jump_frames']:
        for t in r[key]:event.append(dict(frame=t,kind=key,supported=t in r['supported_swaps'] and key=='swap_frames'))
    missing=~m[:,:2].any(1)
    for t in np.flatnonzero(missing & ~np.r_[False,missing[:-1]]):
        event.append(dict(frame=int(t),kind='missing'))
    r.update(events=sorted(event,key=lambda e:e['frame']),preview=stable.tolist(),coverage=r['visible']/len(h),
             pose_coverage=r['pose_frames']/len(h),frame_base=0,version='SignScope 0.3')
    return r


def demo(kind):
    n=54
    h=np.zeros((n,2,21,3))
    p=np.zeros((n,33,3))
    m=np.zeros((n,3),bool)
    p[:,[0,11,12,13,14,16],:2]=[[.50,.23],[.68,.45],[.32,.45],[.78,.68],[.23,.69],[.23,.89]]
    p[:,[23,24],:2]=[[.63,.93],[.37,.93]]
    m[:,2]=True
    for t in range(n):
        slot=int(kind=='swap' and 18<=t<33)
        wrist=np.array([.64+.1*np.sin(t/9),.42+.055*np.cos(t/9)])
        p[t,15,:2]=wrist
        if kind=='gap' and 20<=t<30:continue
        m[t,slot]=True
        h[t,slot,0,:2]=wrist
        for j in range(5):
            for a in range(4):
                h[t,slot,1+j*4+a,:2]=wrist+[(j-2)*(.017+.006*a),-(.043+.029*a)*[.62,.94,1,.91,.76][j]]
    if kind=='jump':h[24,0,8,0]+=.16
    return dict(hands=h.round(6).tolist(),pose=p.round(6).tolist(),masks=m.astype(int).tolist(),aspect=1.)


@lru_cache(maxsize=1)
def index():
    if not (OUT/'clips.json').exists():return {}
    return {r['video_id']:r for r in json.loads((OUT/'clips.json').read_bytes()) if r['label']!='no_event'}


@lru_cache(maxsize=1)
def locations():
    loc={}
    for f in (DATA/'features').glob('*/*.npz'):
        with np.load(f) as z:
            for i,u in enumerate(z['video_id'].tolist()):
                if u in index():loc[u]=(f,i)
    return loc


@app.get('/')
def home():return FileResponse(HERE/'index.html')


@app.get('/atlas')
def atlas():
    if not ATLAS.exists():raise HTTPException(404,'Атлас ещё не собран')
    return FileResponse(ATLAS)


@app.get('/catalog')
def catalog():
    return dict(videos=sorted(available().intersection(index())),atlas=ATLAS.exists(),clips=[[u,r['label'],r['flags']] for u,r in index().items()])


@app.get('/clip/{uid}')
def clip(uid:str):
    if uid in ('clean','swap','gap','jump'):return demo(uid)
    if uid not in index() or uid not in locations():raise HTTPException(404,'Запись не найдена')
    f,i=locations()[uid]
    with np.load(f) as z:
        a,b=z['offsets'][i:i+2]
        return dict(hands=np.stack([z['h0'][a:b],z['h1'][a:b]],1).tolist(),pose=z['pose'][a:b].tolist(),
                    masks=z['masks'][a:b].astype(int).tolist(),aspect=float(z['width'][i]/z['height'][i]))


@app.post('/check')
async def check(request:Request):
    raw=bytearray()
    async for chunk in request.stream():
        if len(raw)+len(chunk)>MAX:raise HTTPException(413,'Файл больше 8 МБ.')
        raw.extend(chunk)
    try:return analyze(json.loads(raw))
    except (ValueError,TypeError,OverflowError,RecursionError) as exc:
        raise HTTPException(422,'Проверьте структуру JSON. '+str(exc)[:160]) from exc

@app.get('/video/{uid}')
def movie(uid:str):
    path=video_path(uid) if uid in index() else None
    if not path:raise HTTPException(404,'Видео не найдено')
    return FileResponse(path,media_type='video/mp4')


@app.get('/timing/{uid}')
def timing(uid:str):
    path=video_path(uid) if uid in index() else None
    if not path:raise HTTPException(404,'Видео не найдено')
    try:
        pts=timestamps(path)
    except (OSError,subprocess.SubprocessError,KeyError,ValueError,IndexError) as exc:
        raise HTTPException(422,'Не удалось прочитать метки времени через ffprobe') from exc
    if len(pts)!=index()[uid]['frames'] or any(x>=y for x,y in zip(pts,pts[1:])):
        raise HTTPException(422,'Кадры видео и координат не совпадают')
    return pts

from .review import router as review_router
app.include_router(review_router)


@app.get('/recovery')
def recovery_page():
    return FileResponse(HERE/'recovery.html')


@app.get('/recovery-tasks')
def recovery_tasks():
    path=DATA/'contact-study/expanded/blind.json'
    if not path.exists():
        return []
    return [{k:r[k] for k in ('id','uid','frame','n','points')}
            for r in json.loads(path.read_bytes()) if r['uid'] in index()]
