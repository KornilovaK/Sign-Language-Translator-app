"""Wait for every local feature shard, then start the frozen augmented baseline.

No network, no purchases. Training starts only when the dataset is complete.
Interrupt safely with Ctrl+C; prepare_full_slovo_features.py resumes downloads.
"""
import hashlib,json,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/slovo-full-study';manifest=DATA/'manifest.json'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()

def main():
    initial=digest(manifest);m=json.loads(manifest.read_text(encoding='utf8'))
    expected=[DATA/'features'/f['path'].split('/')[1]/(Path(f['path']).stem+'.npz') for f in m['files']]
    last=-1;start=time.monotonic();last_message=0
    print('Queued: complete',len(expected),'feature shards, then start augmented training; no test scoring.',flush=True)
    while True:
        ready=[p for p in expected if p.is_file() and p.with_suffix('.json').is_file()];n=len(ready)
        if n!=last or time.monotonic()-last_message>=45:
            print('ready',n,'/',len(expected),'elapsed',round(time.monotonic()-start),'s',flush=True);last=n;last_message=time.monotonic()
        if n==len(expected):break
        if time.monotonic()-start>3*60*60:raise TimeoutError('Dataset incomplete after 3 hours; inspect downloader logs and rerun')
        time.sleep(10)
    if digest(manifest)!=initial:raise ValueError('Manifest changed while waiting; abort')
    for p in expected:
        audit=json.loads(p.with_suffix('.json').read_text(encoding='utf8'))
        if audit.get('sha256')!=digest(p):raise ValueError('Corrupted feature shard '+str(p))
    print('All local shard hashes verified. Starting full training.',flush=True)
    last_checkpoint=ROOT/'models/full-slovo-augmented-last.pt'
    cmd=[sys.executable,'-m','experiments.train_full_slovo','--epochs','20','--batch-size','32','--threads','2']
    # A prior run may have seen examples that now belong to validation/test.
    # Never infer compatibility from the filename alone.
    import torch
    warmup = ROOT/'models/full-slovo-augmented-warmup.pt'
    for candidate, flag in ((last_checkpoint, '--resume'), (warmup, '--init-warmup')):
        if candidate.exists():
            saved = torch.load(candidate, map_location='cpu', weights_only=True)
            if saved.get('manifest_sha256') == initial:
                cmd.append(flag)
                break
            print('Ignoring checkpoint from another manifest:', candidate.name, flush=True)
    subprocess.run(cmd,cwd=str(ROOT),check=True)
if __name__=='__main__':main()
