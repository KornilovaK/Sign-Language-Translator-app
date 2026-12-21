"""Local annotation queue, isolated from the training data and test partition."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pathlib import Path
from functools import lru_cache
import json,random
from preprocessing.slovo_data import DATA

router=APIRouter()
ROOT=DATA/'mirror-audit'

def read(name,default):
    p=ROOT/name
    return json.loads(p.read_bytes()) if p.exists() else default

@router.get('/review')
def review():
    return FileResponse(Path(__file__).with_name('review.html'))

@router.get('/dictionary')
def dictionary():
    return read('lexicon.json',[])

@lru_cache(maxsize=1)
def prepare():
    if not (ROOT/'all-hands-v2.jsonl').exists():return [],{}
    original={x['uid']:x for x in map(json.loads,(ROOT/'all-hands.jsonl').read_text().splitlines())}
    pool={k:[] for k in ['regression','orientation','dual','switch','stable']}
    labels={r['video_id']:r['source_gloss'] for r in read('../balanced-v2/train.json',[])}
    transfer=read('transfer.json',{})
    anchors=read('anchors.json',{})
    clips={}
    for x in map(json.loads,(ROOT/'all-hands-v2.jsonl').read_text().splitlines()):
        if not x['train']:continue
        u=x['uid'];old=original[u]
        if len(old['after'])>len(old['before']):k='regression'
        elif u in anchors or transfer.get(u,{}).get('proposal','unknown')!='unknown':k='orientation'
        elif x['dual']:k='dual'
        elif x['before']:k='switch'
        else:k='stable'
        pool[k].append(u)
        frame=next(iter(old['after'] if k=='regression' else x['before']),x['n']//2)
        clips[u]=dict(uid=u,label=labels[u],frames=x['n'],frame=frame)
    rng=random.Random(704)
    queue=[]
    for key,limit in zip(pool,[27,80,80,110,103]):
        ids=sorted(pool[key])
        queue.extend(rng.sample(ids,min(len(ids),limit)))
    rng.shuffle(queue)
    return [clips[u] for u in queue],clips

@router.get('/review-queue')
def queue():
    return prepare()[0]

@router.get('/review-clip/{uid}')
def selected(uid:str):
    if uid not in prepare()[1]:raise HTTPException(404,'Нет записи в train')
    return prepare()[1][uid]

@router.get('/evidence/{uid}')
def evidence(uid:str):
    selected(uid)
    refs=read('transfer.json',{}).get(uid,{})
    return dict(anchor=read('anchors.json',{}).get(uid),proposal=refs.get('proposal','unknown'),
                references=[x for x in refs.get('evidence',[]) if x[0] in prepare()[1]])
