"""Joint uncertainty in response rates, preferences and the downstream flight action."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from fresh_answers import log_beta
from flight_calibration import checked_json, catalog_id, response_channel, ROOT
from question_robustness import save

POLICIES = ('pool','fresh','half','adaptive','constant')


def prepare(source):
    hashes=json.loads((ROOT/'results/limited_feedback_pilot/summary.json').read_text())['hashes']
    splits=checked_json(ROOT/'results/learn_question_value/splits.json',hashes['splits'])
    train=checked_json(source/'train.json',hashes['train'])
    theta=np.array([train[i]['reward_function'] for i in splits['prior_fit_record_ids']])
    specs=splits['tasks']['validation']
    opts=[train[s['record']]['rounds'][-1]['options'] for s in specs]
    assert all(catalog_id(o)==s['hash'] for o,s in zip(opts,specs))
    # The posterior mean coefficients suffice for a linear flight utility.
    signals=np.concatenate([response_channel(np.sign(theta[:,j]).astype(int),e,p)
                            for j in (7,6) for e,p in ((1,0),(0,1))],axis=1)
    return theta,signals,np.array(opts)


def choices(theta, signals, opts, indices):
    joint=signals[indices].T@theta[indices]/len(indices)
    totals=np.einsum('rf,iaf->ira',joint,opts)
    actions = totals.argmax(2)
    unseen = signals[indices].sum(0)==0
    actions[:,unseen] = (opts@theta[indices].mean(0)).argmax(1)[:,None]
    return totals,actions


def one(seed,prepared):
    theta,signals,opts=prepared
    truth,optimal=choices(theta,signals,opts,np.arange(len(theta)))
    def values(totals,actions):
        return np.take_along_axis(totals,actions[:,:,None],axis=2).reshape(len(opts),2,2,7).sum(3)
    optimal_score=values(truth,optimal)
    rng=np.random.default_rng([20261129,903,seed])
    sample=rng.integers(len(theta),size=256)
    results=[]
    for n in (16,64,256):
        est,selected=choices(theta,signals,opts,sample[:n])
        estimated=values(est,selected)
        executed=values(truth,selected)
        no_obs=opts@theta[sample[:n]].mean(0)
        no_obs_true=(opts@theta.mean(0))[np.arange(len(opts)),no_obs.argmax(1)]
        base=no_obs.max(1)
        for direction in (0,1):
            init=np.array([[.30,.20,.50],[.60,.20,.20]])[::1 if direction==0 else -1]
            old=np.array([rng.multinomial(256,r) for r in init])
            for shift in (0,.05,.15,.30):
                rates=init.copy()
                rates[:,0]+=np.array([1,-1])[::1 if direction==0 else -1]*shift
                rates[:,2]=1-rates[:,:2].sum(1)
                new=np.array([rng.multinomial(16,r) for r in rates])
                change=np.exp(-np.logaddexp(0,-(log_beta(old)+log_beta(new)-log_beta(old+new)-log_beta(np.zeros(3))).sum()))
                pool=(old+new+1)/275
                fresh=(new+1)/19
                half=((old/16)+new+1)/35
                actual=(executed*rates[:,:2]).sum(2)+no_obs_true[:,None]*rates[:,2]
                truth_unknown=(opts@theta.mean(0)).max(1)
                oracle=((optimal_score*rates[:,:2]).sum(2)+truth_unknown[:,None]*rates[:,2]).max(1)[72:]
                losses=[]
                for policy,probs in zip(POLICIES,(pool,fresh,half,pool+change*(fresh-pool),fresh)):
                    predicted=(estimated*probs[:,:2]).sum(2)+base[:,None]*probs[:,2]
                    question=predicted[:72].mean(0).argmax() if policy=='constant' else predicted[72:].argmax(1)
                    reward=actual[np.arange(72,len(opts)),question]
                    assert np.min(oracle-reward)>-1e-9
                    losses.append((oracle-reward).mean())
                diff=losses[3]-losses[2]
                results.append([*losses,diff,diff*diff,change])
    return results


def main(source,cache,blocks):
    prepared=prepare(source)
    batch=32
    cache.mkdir(exist_ok=True,parents=True)
    version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    start=time.monotonic()
    total=0
    for i in range(blocks):
        file=cache/f'{version}-{i}.npy'
        if not file.exists():
            stats=np.sum([one(i*batch+j,prepared) for j in range(batch)],axis=0)
            temp=file.with_suffix('.tmp.npy')
            np.save(temp,stats)
            temp.replace(file)
        total=total+np.load(file,allow_pickle=False)
        if (i+1)%4==0 or i+1==blocks:
            reps=(i+1)*batch
            rows=[]
            for a,(n,d,s) in zip(total/reps,((n,d,s) for n in (16,64,256) for d in ('price','stops') for s in (0,.05,.15,.30))):
                rows.append(dict(profiles=n,initial_rare=d,shift=s,repeats=reps,**dict(zip(POLICIES,a[:5])),
                                 adaptive_minus_half=a[5],mc_se=np.sqrt(max(0,a[6]-a[5]**2)/(reps-1)),change_weight=a[7]))
            save('fresh_profiles.csv',rows)
    print(blocks*batch,'repeats per scenario;',round(time.monotonic()-start),'seconds')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--blocks',type=int,default=128)
    a=p.parse_args()
    main(a.source,a.cache,a.blocks)
