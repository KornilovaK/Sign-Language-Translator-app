"""Download only requested hand/pose Parquet column ranges; never face column.

Outputs compact per-shard arrays locally. Original full-file checksums cannot
be verified for range-only downloads: the manifest records source LFS hashes,
and local outputs receive their own SHA-256 for later corruption detection.
"""
import argparse,hashlib,json,os,tempfile,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np,pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/slovo-full-study';OUT=DATA/'features';REV='a5a732c9b8d9a0bab7d97870df4c4bbfdd83bfdc'
BASE=f'https://huggingface.co/datasets/karinversan/slovo-full-landmarks/resolve/{REV}/'
COLS=['video_id','gloss','signer_id','width','height','num_frames_extracted','fps','split','hand_0','hand_1','pose','hand_0_mask','hand_1_mask','pose_mask']

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(1024*1024):h.update(b)
 return h.hexdigest()

def readrange(url,a,b):
 for retry in range(5):
  try:
   with urlopen(Request(url,headers={'Range':f'bytes={a}-{b}','User-Agent':'Mozilla/5.0 research features'}),timeout=120) as r:
    if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {a}-{b}/'):raise ValueError('server ignored byte range')
    data=r.read(b-a+2)
    if len(data)!=b-a+1:raise ValueError(f'incomplete byte range: {len(data)} vs {b-a+1}')
    return data
  except Exception:
   if retry==4:raise
   time.sleep(2+retry)

def ranges_for_columns(meta, prefix, tail_start):
 spans=[]
 for g in range(meta.num_row_groups):
  rg=meta.row_group(g)
  for i in range(rg.num_columns):
   c=rg.column(i);name=c.path_in_schema.split('.')[0]
   if name not in COLS:continue
   offsets=[x for x in (c.dictionary_page_offset,c.data_page_offset) if x is not None and x>=0]
   start=min(offsets);end=start+c.total_compressed_size-1
   if start>=tail_start or end<prefix:continue
   spans.append((max(start,prefix),min(end,tail_start-1)))
 spans.sort();merged=[]
 for start,end in spans:
  if merged and start<=merged[-1][1]+1:merged[-1]=(merged[-1][0],max(merged[-1][1],end))
  else:merged.append((start,end))
 return merged

def convert(row,item):
 path=row['path'];split=path.split('/')[1];out=OUT/split/(Path(path).stem+'.npz');audit=out.with_suffix('.json');out.parent.mkdir(parents=True,exist_ok=True)
 if out.exists() and audit.exists():
  info=json.loads(audit.read_text(encoding='utf8'))
  if info.get('sha256')==digest(out):return {'path':path,'status':'cached','clips':info['clips']}
  raise ValueError('Local checksum mismatch '+str(out))
 size=row['size'];prefix=min(512*1024,size);tail_start=max(0,size-256*1024);url=BASE+path
 with tempfile.NamedTemporaryFile(prefix='slovo-columns-',dir='/tmp') as f:
  f.truncate(size);f.seek(0);f.write(readrange(url,0,prefix-1));f.seek(tail_start);f.write(readrange(url,tail_start,size-1));f.flush()
  pf=pq.ParquetFile(f.name);spans=ranges_for_columns(pf.metadata,prefix,tail_start);bytes_read=prefix+size-tail_start
  for a,b in spans:f.seek(a);f.write(readrange(url,a,b));bytes_read+=b-a+1
  f.flush();table=pq.ParquetFile(f.name).read(columns=COLS,use_threads=False);data=table.to_pylist()
 arrays={k:[] for k in ('h0','h1','pose','masks')};offset=[0];ids=[]; widths=[];heights=[];fps=[];n_no_hands=0
 for r in data:
  if r['split']!=split:raise ValueError('split mismatch')
  n=r['num_frames_extracted'];h0=np.asarray(r['hand_0'],np.float32);h1=np.asarray(r['hand_1'],np.float32);pose=np.asarray(r['pose'],np.float32)
  masks=np.stack([r['hand_0_mask'],r['hand_1_mask'],r['pose_mask']],axis=-1).astype(bool)
  if n<1 or h0.shape!=(n,21,3) or h1.shape!=(n,21,3) or pose.shape!=(n,33,3) or masks.shape!=(n,3):raise ValueError('unexpected shape '+r['video_id'])
  if not (np.isfinite(h0).all() and np.isfinite(h1).all() and np.isfinite(pose).all()):raise ValueError('non-finite '+r['video_id'])
  if r['width']<=0 or r['height']<=0 or not r['fps']>0:raise ValueError('bad metadata '+r['video_id'])
  n_no_hands+=int(not masks[:,:2].any());ids.append(r['video_id']);widths.append(r['width']);heights.append(r['height']);fps.append(r['fps']);offset.append(offset[-1]+n)
  for k,v in [('h0',h0),('h1',h1),('pose',pose),('masks',masks)]:arrays[k].append(v)
 if len(set(ids))!=len(ids):raise ValueError('duplicate video ids')
 tmp=out.with_name(out.stem+'.partial.npz')
 np.savez_compressed(tmp,video_id=np.array(ids),offsets=np.array(offset,np.int64),width=np.array(widths),height=np.array(heights),fps=np.array(fps,np.float32),
  **{k:np.concatenate(v,axis=0) for k,v in arrays.items()});tmp.replace(out)
 info={'source':path,'revision':REV,'source_sha256_fullfile_unchecked':row['sha256'],'downloaded_range_bytes':bytes_read,'source_bytes':size,
  'clips':len(ids),'frames':offset[-1],'clips_without_hands':n_no_hands,'sha256':digest(out)}
 audit.write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 return {'path':path,'status':'extracted','clips':len(ids),'downloaded_MB':round(bytes_read/1e6,1),'nohands':n_no_hands}

def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--partition',choices=['train','test','both'],default='both');p.add_argument('--max-shards',type=int);p.add_argument('--start-index',type=int,default=0);a=p.parse_args()
 if not 1<=a.workers<=4:p.error('workers must be 1–4')
 manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'));files=[x for x in manifest['files'] if a.partition=='both' or x['path'].split('/')[1]==a.partition]
 files.sort(key=lambda x:(x['path'].split('/')[1]!='train',x['path']));files=files[a.start_index:];files=files[:a.max_shards] if a.max_shards else files
 results=[];errors=[];start=time.monotonic()
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures={pool.submit(convert,r,manifest):r for r in files}
  for n,f in enumerate(as_completed(futures),1):
   try:res=f.result();results.append(res);print(n,'/',len(files),res,'elapsed',round(time.monotonic()-start),flush=True)
   except Exception as e:errors.append({'path':futures[f]['path'],'error':str(e)});print(n,'/',len(files),'ERROR',errors[-1],flush=True)
 (DATA/'feature-download-report.json').write_text(json.dumps({'results':results,'errors':errors},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 if errors:raise SystemExit('Incomplete feature preparation; errors in feature-download-report.json')
if __name__=='__main__':main()
