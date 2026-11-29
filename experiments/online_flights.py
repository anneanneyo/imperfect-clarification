"""Prequential evaluation with a disjoint empirical preference population."""
import argparse
import json
from pathlib import Path
import numpy as np
from fresh_profiles import prepare, choices
from question_robustness import ROOT, checked_json, save, response_channel

NAMES=('all','window','decay','mixture','constant')


def setup(source):
    theta,signals,opts=prepare(source)
    hashes=json.loads((ROOT/'results/limited_feedback_pilot/summary.json').read_text())['hashes']
    train=checked_json(source/'train.json',hashes['train'])
    known=set(map(tuple,theta))
    other=np.array([r['reward_function'] for r in train if tuple(r['reward_function']) not in known])
    assert len(other)==len(set(map(tuple,other)))==145
    channels=np.concatenate([response_channel(np.sign(other[:,j]).astype(int),e,p)
                             for j in (7,6) for e,p in ((1,0),(0,1))],axis=1)
    est,actions=choices(theta,signals,opts,np.arange(len(theta)))
    truth,optimal=choices(other,channels,opts,np.arange(len(other)))
    old=(opts@theta.mean(0)).argmax(1)
    def tensor(totals,picks,pop,default):
        pair=np.take_along_axis(totals,picks[:,:,None],axis=2).reshape(len(opts),2,2,7).sum(3)
        empty=(opts@pop.mean(0))[np.arange(len(opts)),default]
        return np.concatenate((pair,np.broadcast_to(empty[:,None,None],(len(opts),2,1))),axis=2)
    return (tensor(est,actions,theta,old),tensor(truth,actions,other,old)[72:],
            tensor(truth,optimal,other,(opts@other.mean(0)).argmax(1))[72:])


def simulate(inputs,direction,path,seed,size):
    est,truth,ideal=inputs
    rng=np.random.default_rng(seed)
    counts=np.zeros((size,3,2,3))
    ring=np.zeros((4,size,2,3))
    weights=np.full((size,3),1/3)
    scores=np.zeros((size,5))
    execution=0.
    for day in range(64):
        mix={'stable':0,'jump':float(day>=32),'gradual':np.clip((day-24)/16,0,1),
             'temporary':float(32<=day<40)}[path]
        exact=np.array([.30+.30*mix,.60-.30*mix])[::1 if direction==0 else -1]
        rates=np.stack([exact,[.2,.2],.8-exact],axis=1)
        pred=(counts+1)/(counts.sum(-1,keepdims=True)+3)
        blend=np.sum(weights[:,:,None,None]*pred,axis=1)
        if day>=16:
            actual=(truth*rates).sum(2)
            oracle=actual.max(1)
            execution+=((ideal*rates).sum(2).max(1)-oracle).mean()/48
            for m,r in enumerate([pred[:,0],pred[:,1],pred[:,2],blend,blend]):
                catalogs=est[:72].mean(0,keepdims=True) if m==4 else est[72:]
                price=r[:,0]@catalogs[:,0].T >= r[:,1]@catalogs[:,1].T
                scores[:,m]+=(oracle-np.where(price,actual[:,0],actual[:,1])).mean(1)/48
        obs=np.stack([rng.multinomial(4,r,size) for r in rates],axis=1)
        logw=np.log(weights)+(obs[:,None]*np.log(pred)).sum(axis=(2,3))
        weights=np.exp(logw-logw.max(1,keepdims=True))
        weights=.95*weights/weights.sum(1,keepdims=True)+.05/3
        counts[:,0]+=obs
        counts[:,1]+=obs-ring[day%4]
        ring[day%4]=obs
        counts[:,2]=counts[:,2]*2**(-.25)+obs
    assert scores.min()>-1e-12 and execution>=-1e-12
    contrast=scores[:,3,None]-scores[:,[0,1,2,4]]
    return np.r_[scores.sum(0),contrast.sum(0),(contrast**2).sum(0),execution*size]


def main(source,cache,blocks):
    import hashlib
    version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    inputs=setup(source)
    cache.mkdir(exist_ok=True,parents=True)
    size=128
    labels=[(d,path) for d in (0,1) for path in ('stable','jump','gradual','temporary')]
    total=0
    for b in range(blocks):
        file=cache/f'{version}-{b}.npy'
        if not file.exists():
            s=np.array([simulate(inputs,d,p,[20261129,47,b,i],size) for i,(d,p) in enumerate(labels)])
            temp=file.with_suffix('.tmp.npy')
            np.save(temp,s)
            temp.replace(file)
        total=total+np.load(file,allow_pickle=False)
        if (b+1)%4==0 or b+1==blocks:
            n=(b+1)*size
            rows=[]
            for (direction,path),a in zip(labels,total/n):
                row=dict(initial_rare=('price','stops')[direction],path=path,logs=n,executor_loss=a[-1],
                         **dict(zip(NAMES,a[:5])))
                for i,name in enumerate(('all','window','decay','constant')):
                    row['mix_minus_'+name]=a[5+i]
                    row['mc_se_'+name]=np.sqrt(max(0,a[9+i]-a[5+i]**2)/(n-1))
                rows.append(row)
            save('online_flights.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--blocks',type=int,default=512)
    a=p.parse_args()
    main(a.source,a.cache,a.blocks)
