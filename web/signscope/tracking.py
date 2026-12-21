"""Two-state Viterbi assignment. No mirroring or interpolation."""
import numpy as np


def track(h, p, masks, aspect, *, conservative=True):
    n = len(h)
    xy = np.array([aspect, 1.])
    hands = h[..., :2] * xy
    pose = p[..., :2] * xy
    seen = masks[:, :2]
    norm = lambda x: np.linalg.norm(x, axis=-1)
    span = norm(pose[:, 11] - pose[:, 12])
    good = masks[:, 2] & (span >= .05)
    scale = np.where(good, span, np.median(span[good]) if good.any() else .3)
    wrists = pose[:, 15:17]
    arm = norm(wrists - pose[:, 13:15]) / scale[:, None]
    valid = good & ((arm > .07) & (arm < 1.5)).all(1)
    dist = norm(hands[:, :, None, 0] - wrists[:, None]) / scale[:, None, None]
    # Only vote if the nearest body wrist is close and unambiguous.
    votes = valid[:, None] & seen & (dist.min(2) < .22) & (abs(dist[:, :, 0]-dist[:, :, 1]) > .15)
    opposite = dist.argmin(2) != np.arange(2)
    unary = np.stack([(votes & opposite).sum(1), (votes & ~opposite).sum(1)], axis=1)*1.3
    unary[:, 1] += .10  # weak preference for unmodified data
    shape = hands - hands[:, :, :1]
    size = norm(shape[:, :, 9]).clip(.01)
    shape /= size[..., None, None]
    # Compare keeping vs exchanging the raw channels between consecutive frames.
    costs = []
    for order in ([0, 1], [1, 0]):
        shared = seen[:-1] & seen[1:, order]
        delta = norm(hands[:-1, :, 0] - hands[1:, order, 0]) / scale[1:, None]
        fingers = np.median(norm(shape[:-1] - shape[1:, order]), axis=2)
        motion = np.minimum(delta*4, 1.8) + .3*np.minimum(fingers, 1)
        cost = np.where(shared, motion, .75*(seen[:-1] ^ seen[1:, order])).sum(1)
        costs.append(cost)
    if conservative:
        # Trust temporal continuity over transient side votes. A Pose-only
        # reversal cannot justify moving a smooth track to another channel.
        a0, a1 = costs
        evidence = a0 - a1
        proposed = evidence > .68
        complete = seen.all(1)
        single = seen.sum(1) == 1
        close = complete & (norm(hands[:,0,0]-hands[:,1,0]) < .21*scale)
        supported = (single[:-1] & single[1:]) | (complete[:-1] & complete[1:])
        # Split at occlusions and hand-count changes; never carry an arbitrary
        # hand assignment from a single hand into a two-hand interval.
        valid_edge = supported & ~(close[1:] | close[:-1])
        transitions = proposed & valid_edge
        result = np.zeros(n, dtype=bool)
        boundaries = np.r_[0,np.flatnonzero(~valid_edge)+1,n]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if end-start < 2 or not transitions[start:end-1].any():
                continue
            parity = np.r_[False,np.cumsum(transitions[start:end-1]) % 2 == 1]
            # Score two globally consistent paths. Cap duplicate Pose votes.
            support = votes[start:end]
            if not support.any():
                continue
            mismatch = (opposite[start:end] != parity[:,None]) & support
            margin = (support.sum(1)-2*mismatch.sum(1)).clip(-1,1).sum()
            if margin == 0:
                continue
            choice = parity if margin > 0 else ~parity
            result[start:end] = choice
        return result
    dp = unary.copy()
    parent = np.zeros((n, 2), dtype=int)
    for t in range(1, n):
        if not seen[t].any() or not seen[t-1].any():
            parent[t] = dp[t-1].argmin()
            continue
        same, flip = costs[0][t-1], costs[1][t-1]+.45
        v = dp[t-1, :, None] + [[same, flip], [flip, same]]
        parent[t] = v.argmin(0)
        dp[t] += v.min(0)
    path = np.zeros(n, dtype=int)
    path[-1] = dp[-1].argmin()
    for t in range(n-1, 0, -1):
        path[t-1] = parent[t, path[t]]
    # Avoid assigning an anatomical side without any support from body pose.
    edges = np.flatnonzero(np.diff(np.r_[False, seen.any(1), False]))
    for a, b in edges.reshape(-1, 2):
        if not votes[a:b].any():
            path[a:b] = 0
    return path.astype(bool)
