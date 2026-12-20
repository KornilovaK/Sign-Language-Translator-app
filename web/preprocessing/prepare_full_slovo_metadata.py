"""Build a metadata-only, signer-disjoint manifest of full Slovo landmarks.

Reads HTTP ranges for Parquet metadata/text columns without face/coordinates.
Precedent signers observed in prior experiments are excluded from val/test.
Raw data and derived metadata are local only; no network upload.
"""
import csv,hashlib,json,os,random,tempfile,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
from pathlib import Path
from urllib.request import Request,urlopen
import pyarrow.parquet as pq
import numpy as np

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/slovo-full-study';DATA.mkdir(exist_ok=True)
REV='a5a732c9b8d9a0bab7d97870df4c4bbfdd83bfdc'
API=f'https://huggingface.co/api/datasets/karinversan/slovo-full-landmarks/tree/{REV}/data?recursive=true'
BASE=f'https://huggingface.co/datasets/karinversan/slovo-full-landmarks/resolve/{REV}/'
PRE=512*1024;TAIL=256*1024
COLUMNS=['video_id','gloss','signer_id','split','num_frames_extracted','fps','begin_frame','end_frame']

def get_range(url,start,end):
    for k in range(4):
        try:
            req=Request(url,headers={'Range':f'bytes={start}-{end}','User-Agent':'Mozilla/5.0 research metadata'})
            with urlopen(req,timeout=60) as res:
                data=res.read(end-start+2);cr=res.headers.get('Content-Range','')
                if res.status!=206 or not cr.startswith(f'bytes {start}-{end}/') or len(data)!=end-start+1:raise ValueError(f'Unexpected range {res.status} {cr} {len(data)}')
                return data
        except Exception:
            if k==3:raise
            time.sleep(1+k)

def get_shard(item):
    path=item['path'];size=item['size'];cache=DATA/'metadata'/f'{path.split("/")[1]}-{Path(path).stem}.json';cache.parent.mkdir(exist_ok=True)
    if cache.exists():return json.loads(cache.read_text(encoding='utf8'))
    a=get_range(BASE+path,0,min(size,PRE)-1);b=get_range(BASE+path,max(0,size-TAIL),size-1)
    with tempfile.NamedTemporaryFile(prefix='slovo-metadata-',dir='/tmp') as tmp:
        tmp.truncate(size);tmp.seek(0);tmp.write(a);tmp.seek(max(0,size-TAIL));tmp.write(b);tmp.flush()
        rows=pq.read_table(tmp.name,columns=COLUMNS).to_pylist()
    source=path.split('/')[1]
    for r in rows:
        if r['split']!=source or not r['video_id'] or not r['signer_id'] or not r['gloss']:raise ValueError('unexpected metadata in '+path)
        r['source_file']=path
    cache.write_text(json.dumps(rows,ensure_ascii=False)+'\n',encoding='utf8');return rows

def main():
    with urlopen(API,timeout=40) as f:files=json.load(f)
    files=[x for x in files if x['path'].endswith('.parquet')];assert len(files)==68,len(files)
    rows=[];errors=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        fs={pool.submit(get_shard,x):x for x in files}
        for n,f in enumerate(as_completed(fs),1):
            try:rows.extend(f.result())
            except Exception as e:errors.append((fs[f]['path'],str(e)))
            if n%10==0 or n==len(files):print('metadata',n,'/',len(files),'rows',len(rows),'errors',len(errors),flush=True)
    if errors:raise SystemExit('Metadata errors '+str(errors))
    ids=[r['video_id'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate video ids')
    # Exclude every person used in any previous Slovo experiment from new val/test.
    prev={r['signer_id'] for r in json.loads((ROOT/'data/slovo-extended/manifest.json').read_text(encoding='utf8'))['samples']}
    all_signers=sorted({r['signer_id'] for r in rows})
    src_signers={s:{r['signer_id'] for r in rows if r['split']==s} for s in ('train','test')}
    cross=src_signers['train']&src_signers['test']
    eligible=sorted(set(all_signers)-prev)
    # Choose groups by metadata only, before viewing predictions or values. Optimize
    # label coverage and approximate split sizes, with prior signers always train.
    classes=sorted({r['gloss'] for r in rows});ci={x:i for i,x in enumerate(classes)};si={x:i for i,x in enumerate(all_signers)}
    matrix=np.zeros((len(all_signers),len(classes)),dtype=np.int16)
    for r in rows:matrix[si[r['signer_id']],ci[r['gloss']]]+=1
    elig=np.array([si[x] for x in eligible]);rng=np.random.default_rng(20261219);best=None
    nval=max(1,round(len(elig)*.20));ntest=max(1,round(len(elig)*.20));total=matrix.sum(0)
    for _ in range(3000):
        perm=rng.permutation(elig);va=perm[:nval];te=perm[nval:nval+ntest]
        vc=matrix[va].sum(0);tc=matrix[te].sum(0);tr=total-vc-tc
        # Coverage first; never allow a class to disappear from train.
        if (tr==0).any():continue
        score=300*((vc==0).sum()+(tc==0).sum())+5*(np.maximum(2-vc,0).sum()+np.maximum(2-tc,0).sum())+abs(vc.sum()-len(rows)*.15)*.05+abs(tc.sum()-len(rows)*.15)*.05
        if best is None or score<best[0]:best=(score,va.copy(),te.copy())
    if best is None:raise ValueError('Cannot construct split with all classes in train')
    val={all_signers[i] for i in best[1]};test={all_signers[i] for i in best[2]}
    for r in rows:r['partition']='val' if r['signer_id'] in val else 'test' if r['signer_id'] in test else 'train'
    sets={p:{r['signer_id'] for r in rows if r['partition']==p} for p in ('train','val','test')}
    assert not (sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'] or prev&sets['val'] or prev&sets['test'])
    labels=sorted({r['gloss'] for r in rows if r['partition']=='train'})
    for r in rows:r['target_id']=labels.index(r['gloss']) if r['gloss'] in labels else None
    out={'source':'karinversan/slovo-full-landmarks','revision':REV,'normalization':'raw_tasks_normalized_xyz_v1',
         'notice':'source mirror license unspecified; local research only; no raw test used for tuning',
         'splitting':'repartitioned all source splits by signer; 3000 seeded candidates optimized solely for label coverage/sizes; previous signers excluded from validation/test',
         'source_split_shared_signers':len(cross),
         'seed':20261219,'previous_signers_count':len(prev),'labels':labels,
         'files':[{'path':x['path'],'size':x['size'],'sha256':x.get('lfs',{}).get('oid')} for x in files],
         'samples':sorted(rows,key=lambda r:r['video_id'])}
    (DATA/'manifest.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    for s in ('train','val','test'):
        z=[r for r in rows if r['partition']==s];count=Counter(r['gloss'] for r in z)
        print(s,'videos',len(z),'signers',len({r['signer_id'] for r in z}),'classes',len(count),'unknown',sum(r['target_id'] is None for r in z),flush=True)
    print('train labels',len(labels),'manifest',DATA/'manifest.json',flush=True)
if __name__=='__main__':main()
