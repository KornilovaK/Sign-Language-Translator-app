"""Reconstruct the exact 11-frame contexts from the previous gap experiment."""
import numpy as np
from analysis.gap_study import OUT, LENGTHS, windows

ROOT = OUT/'sequences'
PARENT = np.array([0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19])


def prepare():
    ROOT.mkdir(exist_ok=True)
    with np.load(OUT/'samples.npz') as z, np.load(OUT/'scores.npz') as scores:
        rows = list(windows())
        uid, signer, t, fps, hands, wrists = map(np.asarray,zip(*rows))
        for key, arr in zip(('uid','signer','t','fps'),(uid,signer,t,fps)):
            np.testing.assert_array_equal(np.repeat(arr,15),z[key])
        np.testing.assert_array_equal(z['length'],np.tile(np.repeat(LENGTHS,3),len(rows)))
        np.testing.assert_array_equal(z['mode'],np.tile(['0','1','both'],5*len(rows)))
        fold = scores['fold'].reshape(-1,15)
        assert (fold==fold[:,:1]).all()
        for s in np.unique(signer):
            assert len(np.unique(fold[signer==s]))==1
        np.savez(ROOT/'windows.npz',uid=uid,signer=signer,fold=fold[:,0],
                 hands=hands.astype('f'),wrists=wrists.astype('f'))
        print(hands.shape,np.bincount(fold[:,0]))


if __name__=='__main__':
    prepare()
