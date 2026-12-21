"""Rank fixed V1 proposals without using target hands, ratings or V2 decisions."""
from collections import Counter
import json
import numpy as np
from analysis.contact_score import D, norm, distance
from analysis.contact_v2 import bones


def family(name):
    if name in ('base', 'tight', 'wide', 'low', 'high'):
        return 'roi'
    if name in ('forward', 'reverse'):
        return 'video'
    return name


def quality(error, scale):
    return 1 / (1 + (error / scale)**2)


def score(x, predictions, wrist, history, seen, t):
    """Input in shoulder units. Scores describe relative evidence, not probabilities."""
    votes = {}
    for key, pair in predictions.items():
        if key == 'ensemble':
            continue
        f = family(key)
        votes[f] = max(votes.get(f, 0), quality(distance(x, pair), .08))
    support = sum(votes.values()) / 6
    separation = 1 - quality(norm(x[0]-x[1]).mean(), .14)
    location = quality(norm(x[:, 0]-wrist).max(), .14)
    motion, anatomy, context = [], [], []
    for i, hand in enumerate(x):
        refs = []
        for direction in (-1, 1):
            for gap in range(1, 9):
                k = t + direction*gap
                if not 0 <= k < len(history):
                    break
                visible = history[k, seen[k, :2]]
                if not len(visible):
                    continue
                costs = norm(visible[:, None, 0] - x[None, :, 0])
                if len(visible) == 2:
                    j = i if costs.trace() <= costs[:, ::-1].trace() else 1-i
                elif costs[0].argmin() == i:
                    j = 0
                else:
                    continue
                refs.append((gap*direction, visible[j]))
                break
        context.append(sum(np.exp(-abs(dt)/5) for dt, _ in refs)/2)
        if not refs:
            motion.append(.4)
            anatomy.append(.4)
            continue
        if len(refs) == 2:
            (a, left), (b, right) = refs
            target = (b*left-a*right)/(b-a)
        else:
            target = refs[0][1]
        dt = min(abs(k) for k, _ in refs)
        motion.append(quality(norm(hand-target).mean(), .09+.04*dt))
        baseline = np.median([bones(y) for _, y in refs], axis=0)
        error = np.abs(np.log((bones(hand)+.012)/(baseline+.012)))
        anatomy.append(quality(np.mean(error), .48))
    components = dict(agreement=support, separation=separation, wrist=location,
                      motion=min(motion), anatomy=min(anatomy), context=min(context))
    weights = np.array([3, 1, 2, 2, 1, 1])
    value = np.exp(np.average(np.log(.05+.95*np.array(list(components.values()))), weights=weights))
    return dict(score=float(value), **{k:float(v) for k,v in components.items()})


def compute(uid, t, fault=None):
    with np.load(D/(uid+'.input.npz')) as raw, np.load(D/(uid+'.out.npz')) as det, \
         np.load(D/(uid+'.pairs.npz')) as pairs:
        p = raw['p'][t,:,:2]
        size = det['size']
        scale = size/norm((p[11]-p[12])*size)
        pred = {k:pairs[k]*scale for k in pairs.files}
        candidate = pred['ensemble'].copy()
        # Corrupt only the final proposal, keeping the other detectors unchanged.
        if fault == 'duplicate':
            candidate[1] = candidate[0]
        elif fault == 'jump':
            candidate[1, :, 0] += .25
        elif fault == 'fingertips':
            candidate[0, 4::4, 1] += .18
        elif fault is not None:
            raise ValueError(fault)
        return score(candidate, pred, p[15:17]*scale, raw['old'][...,:2]*scale,
                     raw['m'].astype(bool), t)


def run():
    rows = json.loads((D/'scores.json').read_bytes())
    scored = {r['uid']:compute(r['uid'],r['frame']) for r in rows if 'ensemble' in r['methods']}
    (D/'confidence.json').write_text(json.dumps(scored,indent=2,allow_nan=False))
    decisions = json.loads((D/'decisions.json').read_bytes())
    ratings = {r['uid']:r['rating'] for r in json.loads((D/'review/visual.json').read_bytes())
               if r['method']=='ensemble'}
    results = {}
    for group in ('loss','masked','single'):
        pool = sorted((r for r in decisions if r['group']==group),
                      key=lambda r:(-scored[r['uid']]['score'],r['uid']))
        v2 = [r for r in pool if r['v2']]
        variants = {'v1':pool,'v2':v2,'v3_equal':pool[:len(v2)]}
        if group != 'single':
            variants.update({f'top_{n}':pool[:n] for n in (15,30,45)})
        results[group] = {}
        for name, sub in variants.items():
            record = dict(n=len(sub))
            if group=='loss':
                record.update(Counter(ratings[r['uid']] for r in sub))
            if group=='masked':
                record.update(within05=sum(r['error']<.05 for r in sub),
                              within10=sum(r['error']<.1 for r in sub),
                              mean_error=float(np.mean([r['error'] for r in sub])))
            results[group][name] = record
            print(group,name,record)
    masked = [r for r in decisions if r['group']=='masked']
    results['stress'] = {fault:sum(compute(r['uid'], r['frame'], fault)['score']
                                   < scored[r['uid']]['score'] for r in masked)
                         for fault in ('duplicate','jump','fingertips')}
    print('Score decreases on injected faults', len(masked), results['stress'])
    (D/'confidence_summary.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    run()
