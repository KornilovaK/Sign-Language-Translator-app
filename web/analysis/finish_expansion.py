"""Score completed video replay. Safe to start during extraction."""
import time
from analysis.video_expand import DEST
from analysis.expanded_controls import collect


if __name__=='__main__':
    last = -1
    touched = time.monotonic()
    while True:
        count = sum(1 for p in DEST.glob('????????-????-????-????-????????????-*.npz')
                    if not p.name.endswith('.tmp.npz'))
        if count!=last:
            print(count,flush=True)
            last,touched = count,time.monotonic()
        if count>=6820:
            collect()
            break
        if time.monotonic()-touched>900:
            raise RuntimeError('Replay stalled. Check run.err and restart video_expand.')
        time.sleep(30)
