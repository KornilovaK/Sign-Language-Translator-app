"""Fetch small selection of source videos for visual/missing-hands audit."""
import csv,json,shutil,time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'data/slovo-full-study'; out=D/'audit-videos';out.mkdir(exist_ok=True)
audit=json.loads((D/'audit-full.json').read_text(encoding='utf8'));bad={r['video_id'] for r in audit['no_hand_clips'] if r['label']!='no_event'}
# First pair from same signer, one letter and one pronoun, selected from metadata.
pair={'6d8c7461-21cf-4fb6-a95f-c4e792974816','726acbe1-9f72-4e4f-91c7-c9ba12db395a'}
select=bad|pair; rows=[]
for split in ('train','test'):
 with (ROOT/f'data/slovo-video-pilot/{split}_filtered.csv').open(encoding='utf8',newline='') as f:
  for r in csv.DictReader(f):
   if r['attachment_id'] in select:rows.append(r)
base='https://huggingface.co/datasets/zavman/rsl-top100-slovo/resolve/6af3979cf9f3c35444bf93552378ef1863f0c884/videos'
for r in rows:
 p=out/(r['attachment_id']+'.mp4');tmp=p.with_suffix('.part')
 if not p.exists():
  for old in (ROOT/'data/slovo-experiment/videos'/p.name,ROOT/'data/slovo-experiment/fresh-test'/p.name,ROOT/'data/slovo-extended/videos'/p.name):
   if old.exists():shutil.copyfile(old,p);break
 if not p.exists():
  url=f'{base}/{r["split"]}/{quote(r["text"],safe="")}/{r["attachment_id"]}.mp4'
  for j in range(3):
   try:
    with urlopen(url,timeout=45) as f,tmp.open('wb') as o:shutil.copyfileobj(f,o)
    if tmp.stat().st_size<1000:raise ValueError('empty')
    tmp.replace(p);break
   except Exception:
    tmp.unlink(missing_ok=True)
    if j==2:raise
    time.sleep(j+1)
 print(r['text'],r['attachment_id'],'bytes',p.stat().st_size,flush=True)
(out/'manifest.json').write_text(json.dumps([{'video_id':r['attachment_id'],'label':r['text'],'source_split':r['split'],'prior_nohands':r['attachment_id'] in bad} for r in rows],ensure_ascii=False,indent=2),encoding='utf8')
