"""Resume the official Kaggle ZIP. Only append fully validated ranges."""
import hashlib
import os
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile

URL = 'https://api.kaggle.com/v1/datasets/download/kapitanov/slovo'
SIZE = 15862148043
ETAG = '52dcf3a24a4c256a7e5410372405dcaa'
ROOT = Path(__file__).resolve().parents[1]/'data/slovo-hd'


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    target = ROOT/'slovo.zip'
    part = ROOT/'kaggle.zip.part'
    if target.exists():
        return
    part.touch(exist_ok=True)
    while part.stat().st_size < SIZE:
        start = part.stat().st_size
        end = min(SIZE, start+32*1024**2)-1
        for retry in range(20):
            result = subprocess.run(['curl','-fsSL','--connect-timeout','45','--max-time','240',
                '--max-filesize',str(end-start+1),'-r',f'{start}-{end}','-D','-','-o',str(ROOT/'chunk.tmp'),URL],
                capture_output=True)
            headers = result.stdout.decode('latin1').lower().splitlines()
            if (result.returncode == 0 and f'content-range: bytes {start}-{end}/{SIZE}' in headers
                and f'etag: "{ETAG}"' in headers and (ROOT/'chunk.tmp').stat().st_size == end-start+1):
                break
            print('Retry', retry, start, result.returncode, flush=True)
            time.sleep(min(60, 5*(retry+1)))
        else:
            raise RuntimeError('Range unavailable or archive changed')
        with part.open('ab') as out:
            out.write((ROOT/'chunk.tmp').read_bytes())
            out.flush()
            os.fsync(out.fileno())
        (ROOT/'chunk.tmp').unlink()
        print(time.strftime('%H:%M:%S'),end+1,SIZE,flush=True)
    checksum = hashlib.md5(usedforsecurity=False)
    with part.open('rb') as src:
        for block in iter(lambda:src.read(2**20), b''):
            checksum.update(block)
    if checksum.hexdigest()!=ETAG:
        raise ValueError('Archive checksum mismatch')
    with ZipFile(part) as z:
        if z.testzip() or len({Path(k).stem for k in z.namelist() if k.endswith('.mp4')})!=20400:
            raise ValueError('Invalid archive')
    part.rename(target)
    print('Verified',target,flush=True)


if __name__=='__main__':
    main()
