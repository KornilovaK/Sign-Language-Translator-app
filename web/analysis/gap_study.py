"""Paired interpolation benchmark on train-v2 only. Run from web as a module."""
from collections import Counter
import json
import numpy as np
from analysis.contact_audit import DATA, masks
from analysis.contact_score import norm, distance
from analysis.recovery_quality import features, KEYS, LIMIT

OUT = DATA/'contact-study'/'gap-study'
LENGTHS = (1, 3, 5, 7, 9)
SEED = 20261221


def windows():
    meta = {r['video_id']: r['signer'] for r in json.loads(
        (DATA/'balanced-v2/prepared/train.json').read_bytes()) if r['label'] != 'no_event'}
    rng = np.random.default_rng(SEED)
    for f in sorted((DATA/'features').glob('*/*.npz')):
        with np.load(f) as z:
            ids, off, p, m, w, h, fps, x, y = [z[k] for k in (
                'video_id','offsets','pose','masks','width','height','fps','h0','h1')]
        hands = np.stack((x[..., :2], y[..., :2]), axis=1)
        for i, uid in enumerate(ids.tolist()):
            if uid not in meta or off[i+1]-off[i] < 11:
                continue
            s = slice(*off[i:i+2])
            aspect = w[i]/h[i]
            valid, _, count, _ = masks(p[s], m[s].astype(bool), aspect)
            ok = valid & (count == 2) & np.isfinite(hands[s]).all((1,2,3))
            starts = np.flatnonzero(np.convolve(ok.astype(int), np.ones(11), 'valid') == 11)
            if not len(starts):
                continue
            start = int(off[i]+rng.choice(starts))
            sl = slice(start, start+11)
            size = np.array([aspect, 1.])
            scale = size / norm((p[start+5,11,:2]-p[start+5,12,:2])*size)
            a = hands[sl]*scale
            wrists = p[sl,15:17,:2]*scale
            # Assign independently per frame. No hidden hand is used to order endpoints.
            direct = norm(a[:,:,0]-wrists).sum(1)
            reverse = norm(a[:,::-1,0]-wrists).sum(1)
            a[reverse < direct] = a[reverse < direct, ::-1]
            yield uid, meta[uid], start+5-int(off[i]), float(fps[i]), a, wrists


def candidate(a, wrists, length, mode):
    # Evaluate the centre of a symmetric gap, not the average over all frames.
    radius = length//2+1
    b = a.copy()
    seen = np.ones((11, 2), bool)
    hide = slice(None) if mode == 'both' else int(mode)
    span = slice(6-radius,5+radius)
    b[span,hide] = 0
    seen[span,hide] = False
    est = b[5].copy()
    est[hide] = (b[5-radius,hide]+b[5+radius,hide])/2
    # Only the interpolation is available; no simulated detector votes.
    x, base = features(est, {}, wrists[5], b, seen, 5)
    err = distance(est,a[5]) if mode == 'both' else norm(est[hide]-a[5,hide]).mean()
    return x, base, float(err)


def generate():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for uid, signer, t, fps, a, wrists in windows():
        for length in LENGTHS:
            for mode in ('0','1','both'):
                x, base, error = candidate(a,wrists,length,mode)
                rows.append((uid,signer,t,fps,length,mode,*x,base,error))
    names = ['uid','signer','t','fps','length','mode',*KEYS,'V3','error']
    table = {k:np.asarray(v) for k,v in zip(names,zip(*rows))}
    assert np.isfinite(table['error']).all()
    np.savez_compressed(OUT/'samples.npz',**table)
    print(len(rows),len(set(table['uid'])),len(set(table['signer'])),Counter(table['fps']),flush=True)


if __name__ == '__main__':
    generate()
