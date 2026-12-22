"""Paired signer resampling for marginal Wasserstein distances on the replay set."""
import json
import numpy as np
from analysis.loss_model import DEST


def run():
    with np.load(DEST/'tracks.npz') as z:
        x,s = z['x'],z['signer']
    risk = np.load(DEST/'oof.npy')
    with np.load(DEST/'events.npz') as z:
        groups = {k:z[k] for k in ['real','random','video']}
    groups['model'] = groups['random']
    ids = np.unique(s[groups['random'][:,3]])
    rng = np.random.default_rng(581)
    counts = np.vstack((np.ones(len(ids)),rng.multinomial(len(ids),np.ones(len(ids))/len(ids),500)))
    distributions = {}
    for name,(t,k,d,i) in ((k,v.T) for k,v in groups.items()):
        w = counts[:,np.searchsorted(ids,s[i])]
        if name=='model':
            w *= risk[t,k]/(1-risk[t,k])
        distributions[name] = (x[t,k],w/w.sum(1,keepdims=True))
    scale = distributions['random'][0].std(0).clip(1e-8)
    ref,p = distributions['real']
    result = {}
    check = json.loads((DEST/"comparison.json").read_bytes())
    vals = {}
    for key in ('random','model','video'):
        a,q = distributions[key]
        diff = np.concatenate((p,-q),axis=1)
        points = np.vstack([ref,a])/scale
        score = np.zeros(len(p))
        for col in points.T:
            ix = col.argsort()
            score += np.abs(diff[:,ix].cumsum(1)[:,:-1])@np.diff(col[ix])
        vals[key] = score/len(scale)
        np.testing.assert_allclose(vals[key][0],check[key]["avg_distance"],atol=1e-8)
    vals['video_minus_model'] = vals['video']-vals['model']
    vals['model_minus_random'] = vals['model']-vals['random']
    for name,v in vals.items():
        result[name] = [float(v[0]),*np.percentile(v[1:],[2.5,97.5]).tolist()]
    result['signers'] = len(ids)
    print(result)
    (DEST/'bootstrap.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
