"""Train-only contiguous loss of observations. D6 layout, no imputation."""
import json
import numpy as np

PAIRED = ('RT7','RT8','RT9')
ARMS = ('RT0','RT3','RT4','RT6',*PAIRED,'RT1','RT2','RT5')
DYNAMIC = ('RT5','RT6',*PAIRED)


class Damage:
    def __init__(self, arm, profile, mean, std):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.hist = np.asarray([profile['one'][:15],profile['empty'][:15]],float)
        self.p = self.hist[1].sum()/self.hist.sum()
        self.cdf = np.cumsum(self.hist,axis=1)
        self.mean,self.std = mean[:126],std[:126]

    def __call__(self, x, rng, force=None):
        # One event at most. One third of training indices are untouched originals.
        if force is None and (self.arm in ('RT0','RT5') or rng.random() >= .45):
            return None
        a=x.numpy()
        present=a[:,220:222].astype(bool)
        visible=present.any(1)
        both=present.all(1)
        if force is not None:
            empty,n=force
        else:
            empty=self.arm=='RT2' or (self.arm!='RT1' and rng.random()<self.p)
            cdf=self.cdf[int(empty)]
            n=int(np.searchsorted(cdf,rng.random()*cdf[-1],side='right'))+1
        # Keep at least 75% of active frames and leave intact evidence on both sides.
        if n>visible.sum()//4 or len(a)<n+2:
            return None
        eligible=visible if empty else both
        prefix=np.r_[0,eligible.cumsum()]
        starts=np.flatnonzero(prefix[n+2:]-prefix[:-n-2]==n+2)+1
        if not len(starts):
            return None
        if self.arm in ('RT4','RT6',*PAIRED) and force is None:
            wrists=(a[:,:126]*self.std+self.mean).reshape(len(a),2,21,3)[:,:,0,:2]
            speed=np.linalg.norm(np.diff(wrists,axis=0,prepend=wrists[:1]),axis=-1)
            speed[~(present & np.roll(present,1,axis=0))]=0
            close=np.linalg.norm(wrists[:,0]-wrists[:,1],axis=-1)
            # Within-clip ranks avoid imposing absolute camera-scale thresholds.
            mid=starts+n//2
            motion=speed[mid].max(1)
            weight=1.+2*(motion>np.quantile(motion,.75))
            if not empty:
                weight+=2*(close[mid]<np.quantile(close[mid],.25))
            start=int(rng.choice(starts,p=weight/weight.sum()))
        else:
            start=int(rng.choice(starts))
        sides=(0,1) if empty else (int(rng.integers(2)),)
        sl=slice(start,start+n)
        for s in sides:
            a[sl,s*63:s*63+63]=0
            a[sl,126+s*42:168+s*42]=0
            a[sl,225+s*63:288+s*63]=0
            a[sl,[220+s,222+s,351+s]]=0
        return ('empty' if empty else 'one',n)
