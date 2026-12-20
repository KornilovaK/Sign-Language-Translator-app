"""Build signer-disjoint Slovo manifests; extra glosses have no old-model target.

Keeps all previous train/validation/test signer assignments, including the already
examined fresh test. Downloads are optional, local-only, and resumable.
"""
import argparse, csv, hashlib, json, shutil, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/slovo-extended'
PREV = ROOT/'data/slovo-experiment'
REVISION = '6af3979cf9f3c35444bf93552378ef1863f0c884'
# Only the first four have provisional mappings, and none is expert-verified.
CANDIDATES = {'я': 0, 'школа': 1, 'ты': 2, 'вы': 12}
EXTRA = ['мочь', 'не', 'да', 'мы', 'хорошо', 'работать', 'ребёнок', 'человек']
LABELS = set(CANDIDATES) | set(EXTRA)

def build():
    previous=json.loads((PREV/'manifest.json').read_text(encoding='utf8'))['samples']
    fresh=json.loads((PREV/'fresh-test/manifest.json').read_text(encoding='utf8'))['samples']
    groups={}
    for r in previous:
        if r['signer_id'] in groups and groups[r['signer_id']] != r['split']: raise ValueError('previous split collision')
        groups[r['signer_id']]=r['split']
    for r in fresh:
        if r['signer_id'] in groups and groups[r['signer_id']] != 'test': raise ValueError('fresh signer overlaps previous train/val')
        groups[r['signer_id']]='test'
    rows=[]
    for source in ['train','test']:
        with (ROOT/f'data/slovo-video-pilot/{source}_filtered.csv').open(encoding='utf8',newline='') as f:
            for r in csv.DictReader(f):
                if r['text'] not in LABELS:continue
                user=r['user_id']
                if user not in groups:
                    v=int.from_bytes(hashlib.sha256(('slovo-extended-20261219:'+user).encode()).digest()[:8], 'big')%100
                    groups[user]='train' if v<70 else 'val' if v<85 else 'test'
                r={'video_id':r['attachment_id'],'signer_id':user,'label':r['text'],
                   'class_id_candidate':CANDIDATES.get(r['text']),'split':groups[user], 'source_split':source,
                   'url':f'https://huggingface.co/datasets/zavman/rsl-top100-slovo/resolve/{REVISION}/videos/{source}/{quote(r["text"],safe="")}/{r["attachment_id"]}.mp4'}
                rows.append(r)
    ids=[r['video_id'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate video id')
    sets={s:{r['signer_id'] for r in rows if r['split']==s} for s in ('train','val','test')}
    assert not(sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'])
    OUT.mkdir(exist_ok=True)
    output={'revision':REVISION,'split':'signer-disjoint; preserve previous assignments; test includes previously examined data and is not fresh',
            'mapping':'four provisional, all others unknown; no assumed equivalents','samples':rows}
    (OUT/'manifest.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    for s in sets:
        print(s, 'videos',sum(r['split']==s for r in rows),'signers',len(sets[s]),'labels',dict(Counter(r['label'] for r in rows if r['split']==s)),flush=True)
    return rows

def download(r):
    p=OUT/'videos'/f'{r["video_id"]}.mp4'
    if p.exists() and p.stat().st_size>1000:return 'existing'
    p.parent.mkdir(exist_ok=True)
    for candidate in (PREV/'videos'/p.name,PREV/'fresh-test'/p.name):
        if candidate.exists():shutil.copyfile(candidate,p);return 'reused'
    tmp=p.with_suffix('.part')
    for n in range(3):
        try:
            with urlopen(r['url'],timeout=40) as f,tmp.open('wb') as out:shutil.copyfileobj(f,out)
            if tmp.stat().st_size<1000:raise ValueError('short response')
            tmp.replace(p);return 'downloaded'
        except Exception:
            tmp.unlink(missing_ok=True)
            if n==2:raise
            time.sleep(n+1)

def main():
    a=argparse.ArgumentParser();a.add_argument('--download',action='store_true');args=a.parse_args()
    rows=build()
    if not args.download:return
    errors=[];counts=Counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        fs={pool.submit(download,r):r for r in rows}
        for n,f in enumerate(as_completed(fs),1):
            try:counts[f.result()]+=1
            except Exception as e:errors.append((fs[f]['video_id'],str(e)))
            if n%20==0 or n==len(rows):print(n,'/',len(rows),'counts',dict(counts),'errors',len(errors),flush=True)
    (OUT/'download-report.json').write_text(json.dumps({'counts':counts,'errors':errors},ensure_ascii=False,indent=2),encoding='utf8')
    if errors:raise SystemExit('Incomplete downloads; see download-report.json')
if __name__=='__main__':main()
