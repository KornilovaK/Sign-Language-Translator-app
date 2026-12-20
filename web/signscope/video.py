"""Serve only catalogued training clips. Cache individual ZIP members on demand."""
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
import json
import subprocess
from tempfile import NamedTemporaryFile

from preprocessing.slovo_data import DATA

HD = DATA.parent / 'slovo-hd'
LOCAL = DATA.parent / 'slovo-extended/videos'


@lru_cache(maxsize=1)
def members(archive):
    with ZipFile(archive) as z:
        return {Path(k).stem:k for k in z.namelist() if k.lower().endswith('.mp4')}


def available():
    archive = HD / 'slovo.zip'
    return {f.stem for f in LOCAL.glob('*.mp4')} | (set(members(archive)) if archive.exists() else set())


def video_path(uid):
    f = LOCAL / (uid+'.mp4')
    if f.is_file():
        return f
    archive = HD / 'slovo.zip'
    if not archive.exists() or uid not in members(archive):
        return None
    cache = HD / 'preview'
    cache.mkdir(exist_ok=True)
    f = cache / (uid+'.mp4')
    if not f.exists():
        with ZipFile(archive) as z, NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(z.read(members(archive)[uid]))
        Path(tmp.name).replace(f)
        for old in sorted(cache.glob('*.mp4'), key=lambda p:p.stat().st_mtime)[:-32]:
            old.unlink(missing_ok=True)
    return f


@lru_cache(maxsize=256)
def timestamps(path):
    raw = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',str(path)], timeout=15)
    pts = [float(x['best_effort_timestamp_time']) for x in json.loads(raw)['frames']]
    return [round(t-pts[0], 6) for t in pts]
