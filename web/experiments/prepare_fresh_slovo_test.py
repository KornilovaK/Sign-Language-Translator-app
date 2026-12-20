"""Download a fresh evaluation split from mirror test participants absent from pilot."""
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/slovo-experiment'
dest=DATA/'fresh-test'
dest.mkdir(exist_ok=True)
old=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
known={r['signer_id'] for r in old['samples']}
ids={'я':0,'ты':2,'вы':12,'школа':1}
csvfile=ROOT/'data/slovo-video-pilot/test_filtered.csv'
with csvfile.open(encoding='utf8',newline='') as f:
    rows=[r for r in csv.DictReader(f) if r['text'] in ids and r['user_id'] not in known]
assert rows and not (set(r['user_id'] for r in rows)&known)
source='https://huggingface.co/datasets/zavman/rsl-top100-slovo/resolve/6af3979cf9f3c35444bf93552378ef1863f0c884/videos/test'
result=[{'video_id':r['attachment_id'],'signer_id':r['user_id'],'label':r['text'],'class_id':ids[r['text']],
         'url':f'{source}/{quote(r["text"],safe="")}/{r["attachment_id"]}.mp4'} for r in rows]
(dest/'manifest.json').write_text(json.dumps({'source_split':'mirror test, excluding all pilot signers',
 'mapping':'tentative','samples':result},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def get(r):
    path=dest/f'{r["video_id"]}.mp4';tmp=path.with_suffix('.part')
    if path.exists() and path.stat().st_size>1000:return
    for attempt in range(3):
        try:
            with urlopen(r['url'],timeout=35) as src,tmp.open('wb') as f:
                while block:=src.read(1024*1024):f.write(block)
            if tmp.stat().st_size<1000:raise ValueError('unexpectedly short file')
            tmp.replace(path);return
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt==2:raise
            time.sleep(attempt+1)
errors=[]
with ThreadPoolExecutor(max_workers=4) as pool:
    futures={pool.submit(get,r):r for r in result}
    for i,future in enumerate(as_completed(futures),1):
        try:future.result()
        except Exception as e:errors.append((futures[future]['video_id'],str(e)))
        if i%5==0 or i==len(futures):print('fresh test download',i,'/',len(result),'errors',len(errors),flush=True)
if errors:raise SystemExit(f'Download errors: {errors}')
print('fresh signers',len({r['signer_id'] for r in result}),'class counts',{c:sum(r['label']==c for r in result) for c in ids})
