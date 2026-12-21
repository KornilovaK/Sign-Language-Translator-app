"""Signer-held-out quality estimation on the Slovo train-v2 contact study."""
from collections import Counter
import json
import numpy as np
from analysis.contact_score import D, align, distance, interp, norm
from analysis.contact_confidence import score

OUT = D / 'quality-v1'
KEYS = ('agreement', 'separation', 'wrist', 'motion', 'anatomy', 'context')
LIMIT = .05


def mask_window(h, m, t, length, hand=None):
    """Return copies. The withheld hand cannot be read even through its mask."""
    if length not in (1, 3, 5) or hand not in (None, 0, 1) or not 0 <= t < len(h):
        raise ValueError('invalid gap')
    a, b = h.copy(), m.copy()
    span = slice(max(0, t-length//2), t+length//2+1)
    channels = slice(0, 2) if hand is None else hand
    a[span, channels] = 0
    b[span, channels] = False
    return a, b


def corrupt(x, kind, rng):
    """Distort a detector proposal, never the reference used for scoring."""
    y = x.copy()
    i = int(rng.integers(2))
    if kind == 'duplicate':
        y[i] = y[1-i]
    elif kind == 'swap':
        y = y[::-1].copy()
    elif kind == 'jump':
        angle = rng.uniform(0, 2*np.pi)
        y[i] += rng.uniform(.04, .30)*np.array([np.cos(angle), np.sin(angle)])
    elif kind == 'fingers':
        y[i, 4::4] += rng.normal(0, .12, (5, 2))
    else:
        raise ValueError(kind)
    return y


def features(candidate, preds, wrist, history, seen, t):
    q = score(candidate, preds, wrist, history, seen, t)
    return np.array([q[k] for k in KEYS]), q['score']


def prepare(row, rng):
    uid, t = row['uid'], row['frame']
    with np.load(D/f'{uid}.input.npz') as raw, np.load(D/f'{uid}.out.npz') as det, \
            np.load(D/f'{uid}.pairs.npz') as pairs:
        p, size = raw['p'][t, :, :2], det['size']
        scale = size / norm((p[11]-p[12])*size)
        wrist = p[15:17]*scale
        h, m = raw['old'][..., :2]*scale, raw['m'].astype(bool)
        preds = {k: pairs[k]*scale for k in pairs.files}
    masked = row['group'] == 'masked'
    truth = h[t].copy() if masked else None
    out = []

    def add(kind, proposal, pool, a, b):
        x, baseline = features(proposal, pool, wrist, a, b, t)
        error = float(distance(proposal, truth)) if masked else None
        out.append(dict(uid=uid, signer=row['signer'], group=row['group'], kind=kind,
                        x=x.tolist(), v3=baseline, error=error))

    a, b = mask_window(h, m, t, 1)
    if 'ensemble' in preds:
        add('ensemble', preds['ensemble'], preds, a, b)
    if masked:
        for k, candidate in preds.items():
            if k != 'ensemble':
                add('detector', candidate, preds, a, b)
        for length in (1, 3, 5):
            for hand in (None, 0, 1):
                a, b = mask_window(h, m, t, length, hand)
                est = interp(a, b, t)
                if est is None:
                    continue
                est = align(est, wrist)
                # Do not reuse the original one-frame interpolation in a longer gap.
                pool = dict(preds, interp=est)
                if hand is not None:
                    visible = a[t, 1-hand]
                    j = int(norm(est[:, 0]-visible[0]).argmin())
                    est = est.copy()
                    est[j] = visible
                add(('both' if hand is None else 'one')+str(length), est, pool, a, b)
        if 'ensemble' in preds:
            a, b = mask_window(h, m, t, 1)
            for k in ('duplicate', 'jump', 'fingers', 'swap'):
                add(k, corrupt(preds['ensemble'], k, rng), preds, a, b)
    return out


def fit(rows):
    # Ridge-regularized logistic regression via Newton steps, unpenalized bias.
    x = np.array([r['x'] for r in rows])
    y = np.array([r['error'] < LIMIT for r in rows], float)
    mean, sd = x.mean(0), x.std(0).clip(.01)
    z = np.column_stack([np.ones(len(x)), (x-mean)/sd])
    w = np.zeros(z.shape[1])
    penalty = np.diag([0.] + [10.]*len(KEYS))
    for _ in range(30):
        p = 1/(1+np.exp(-np.clip(z@w, -30, 30)))
        delta = np.linalg.solve((z.T*(p*(1-p)))@z + penalty, z.T@(p-y)+penalty@w)
        w -= delta
        if norm(delta) < 1e-8:
            break
    return dict(keys=KEYS, threshold=LIMIT, mean=mean.tolist(), sd=sd.tolist(), weights=w.tolist())


def predict(model, x):
    z = (np.array(x)-model['mean'])/model['sd']
    return float(1/(1+np.exp(-np.clip(model['weights'][0]+z@model['weights'][1:], -30, 30))))


def metrics(rows, key, keep):
    ranked = sorted(rows, key=lambda r: (-r[key], r['uid']))
    e = np.array([r['error'] for r in ranked])
    q = np.array([r[key] for r in ranked])
    pos, neg = q[e<LIMIT], q[e>=LIMIT]
    auc = None
    if len(pos) and len(neg):
        d = pos[:, None]-neg
        auc = float((d>0).mean()+.5*(d==0).mean())
    return dict(n=len(rows), auc=auc, kept=keep, good=int(sum(e[:keep]<LIMIT)),
                mean_error=float(e[:keep].mean()), risk_area=float(np.mean(
                    np.cumsum(e>=LIMIT)/np.arange(1, len(e)+1))))


def run():
    rng = np.random.default_rng(20261221)
    raw = json.loads((D/'scores.json').read_bytes())
    train = json.loads((D.parent.parent/'balanced-v2/prepared/train.json').read_bytes())
    lookup = {r['video_id']:r['signer'] for r in train}
    assert all(lookup[r['uid']] == r['signer'] for r in raw)
    rows = [r for item in raw if item['group'] == 'masked' or (
        item['group'] == 'loss' and 'ensemble' in item['methods']) for r in prepare(item, rng)]
    # A swap is invisible to the order-invariant target. Keep it for diagnostics only.
    samples = [r for r in rows if r['group']=='masked' and r['kind']!='swap']
    for signer in sorted({r['signer'] for r in rows}):
        model = fit([r for r in samples if r['signer'] != signer])
        for r in rows:
            if r['signer'] == signer:
                r['learned'] = predict(model, r['x'])
    OUT.mkdir(exist_ok=True)
    report = dict(training_examples=len(samples), counts=dict(Counter(r['kind'] for r in samples)),
                  clips=len({r['uid'] for r in samples}), signers=len({r['signer'] for r in samples}))
    decisions = {r['uid']:r['v2'] for r in json.loads((D/'decisions.json').read_bytes())}
    ratings = {r['uid']:r['rating'] for r in json.loads((D/'review/visual.json').read_bytes())
               if r['method']=='ensemble'}
    for group in ('masked','loss'):
        subset = [r for r in rows if r['group']==group and r['kind']=='ensemble']
        n = sum(decisions[r['uid']] for r in subset)
        report[group] = {}
        for key in ('v3','learned'):
            if group=='masked':
                report[group][key] = metrics(subset,key,n)
            else:
                top = sorted(subset,key=lambda r:(-r[key],r['uid']))[:n]
                report[group][key] = dict(Counter(ratings[r['uid']] for r in top))
    for prefix in ('one','both'):
        subset = [r for r in samples if r['kind'].startswith(prefix)]
        report[prefix] = {key:metrics(subset,key,int(.8*len(subset))) for key in ('v3','learned')}
    for name, obj in [('model',fit(samples)), ('predictions',rows), ('report',report)]:
        (OUT/f'{name}.json').write_text(json.dumps(obj,allow_nan=False,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    run()
