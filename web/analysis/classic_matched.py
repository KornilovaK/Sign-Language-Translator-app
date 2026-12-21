"""Hold training clips fixed too when isolating the change of window size."""
import numpy as np
from analysis.classic_gate import OUT, DEST, fit, decide, make_data, LIMIT


def run():
    keep=np.load(DEST/'context-21.npz')['keep']
    d=make_data(11)
    x,y,peak,g=[d[k][keep.repeat(15)] for k in ('x','mean','peak','fold')]
    choice=np.full(len(g),-1)
    failure=np.full(len(g),np.nan)
    for fold in range(5):
        a=g!=fold
        s,q=fit(x[a],y[a],peak[a]>=LIMIT)
        choice[~a],failure[~a],_=decide(s,q,x[~a],1)
        print('matched',fold,flush=True)
    assert np.isfinite(failure).all() and (choice>=0).all()
    np.savez(OUT/'matched-11.npz',choice=choice,risk=failure,mean=y,peak=peak,keep=keep)


if __name__=='__main__':
    run()
