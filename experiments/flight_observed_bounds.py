"""Finite-log calibration; paired comparison to an estimated constant question."""
import argparse
from pathlib import Path
import numpy as np
from question_robustness import additional_catalogs, components, MODES, save


def experiment(source, repetitions=10000):
    (adapt, _), (dev, _) = components(source)
    rows = []
    groups = {"development":dev, "additional":additional_catalogs(source)}
    for mode_id,(mode,rates) in enumerate(list(MODES.items())[1:]):
        rates = np.array(rates)
        for n in (4,16,64,256,1024):
            rng = np.random.default_rng([20261129,mode_id,n])
            counts = np.stack([rng.multinomial(n,[*r,1-r.sum()],repetitions)[:,:2] for r in rates],axis=1)
            estimate = counts/n
            radius = np.sqrt(np.log(8/.05)/(2*n))
            covered = (abs(estimate-rates)<=radius).all(axis=(1,2))
            constant = np.einsum('rjk,jk->rj',estimate,adapt.mean(0)).argmax(1)
            for group,values in groups.items():
                # Nonnegative gains. A rectangular outer bound is conservative on the simplex.
                v = np.maximum(values,0)
                assert np.max(abs(values-v))<1e-10
                true = np.einsum('jk,ijk->ij',rates,v)
                diff = np.where(constant[:,None]==0,true[:,1]-true[:,0],true[:,0]-true[:,1])
                estimates = np.einsum('rjk,ijk->rij',estimate,v)
                lo = np.einsum('rjk,ijk->rij',np.maximum(0,estimate-radius),v)
                hi = np.einsum('rjk,ijk->rij',np.minimum(1,estimate+radius),v)
                for policy,lower,upper in [('certified',lo,hi),('point',estimates,estimates)]:
                    switch = np.where(constant[:,None]==0,lower[:,:,1]-upper[:,:,0],lower[:,:,0]-upper[:,:,1])>1e-10
                    harm = (switch & (diff < -1e-10)).any(1)
                    if policy=='certified':
                        assert not (covered & harm).any()
                    delta = (switch*diff).mean(1)
                    rows.append(dict(group=group,mode=mode,policy=policy,total_answers=2*n,radius=radius,
                                     logs=repetitions,coverage=covered.mean(),switch_share=switch.mean(),
                                     any_harm=harm.mean(),gain=delta.mean(),mc_se=delta.std(ddof=1)/np.sqrt(repetitions)))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    args=p.parse_args()
    save('flight_observed_bounds.csv',experiment(args.source))
