"""Stress test a frozen question rule when response frequencies change after calibration."""
import argparse
from pathlib import Path
import numpy as np
from question_robustness import components, additional_catalogs, save


def run(source, batch_count):
    (adapt,_),_ = components(source)
    v = np.maximum(additional_catalogs(source),0)
    # Probability of a partial response stays at .25. Total mass remains one.
    # After calibration the exact-answer probabilities move toward each other,
    # then cross. The same log is replayed at every drift strength.
    rng = np.random.default_rng(20261130)
    counts = {}
    batches = 0
    while batches < batch_count:
        for direction in (0,1):
            init = np.array([[.25,.25],[.75,.25]])[::1 if direction==0 else -1]
            for n in (64,256,1024):
                est = np.stack([rng.multinomial(n,[*r,1-r.sum()],512)[:,:2]/n for r in init],axis=1)
                const = np.einsum('rjk,jk->rj',est,adapt.mean(0)).argmax(1)
                radius = np.sqrt(np.log(160)/(2*n))
                lo = np.einsum('rjk,ijk->rij',np.maximum(0,est-radius),v)
                hi = np.einsum('rjk,ijk->rij',np.minimum(1,est+radius),v)
                switch = np.where(const[:,None]==0,lo[:,:,1]-hi[:,:,0],lo[:,:,0]-hi[:,:,1])>1e-10
                for drift in (-.25,-.10,0,.05,.10,.20,.25,.40,.50):
                    rates = init.copy()
                    rates[:,0] += np.where(init[:,0]<.5,drift,-drift)
                    rates[:,1] = np.minimum(rates[:,1],1-rates[:,0])
                    actual = (rates*v).sum(2)
                    benefit = switch*np.where(const[:,None]==0,actual[:,1]-actual[:,0],actual[:,0]-actual[:,1])
                    key = direction,2*n,drift
                    acc = counts.setdefault(key,np.zeros(3))
                    acc += [len(est), (benefit.min(1)<-1e-10).sum(), benefit.mean(1).sum()]
        batches += 1
    rows = [dict(initial_rare=('price','stops')[direction],observations=n,drift=d,logs=int(a[0]),
                 any_harm=a[1]/a[0],mean_gain=a[2]/a[0]) for (direction,n,d),a in counts.items()]
    save('flight_channel_drift.csv',rows)
    print('Logs per cell:',int(rows[0]['logs']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--batches',type=int,default=100)
    args=p.parse_args()
    run(args.source,args.batches)
