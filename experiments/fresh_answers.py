"""Updating a question policy after a second balanced response log."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from math import lgamma

LOG_GAMMA = np.array([0.] + [lgamma(i) for i in range(1, 1024)])
from question_robustness import components, additional_catalogs, ROOT

METHODS = ('old','pool','fresh','constant','adaptive')
SHIFTS = (0.,-.1,.1,.5)


def log_beta(counts):
    return LOG_GAMMA[(counts+1).astype(int)].sum(-1)-LOG_GAMMA[(counts.sum(-1)+3).astype(int)]


def hist(rng, rates, n, size):
    return np.stack([rng.multinomial(n,r,size) for r in rates],axis=1)


def batch(data, adapt, seed, size):
    rng = np.random.default_rng(seed)
    summaries = []
    for direction in (0,1):
        init = np.array([[.25,.25,.5],[.75,.25,0.]])[::1 if direction==0 else -1]
        old = hist(rng,init,256,size)
        for shift in SHIFTS:
            rates = init.copy()
            rates[:,0] += np.where(init[:,0]<.5,shift,-shift)
            rates[:,1] = np.minimum(rates[:,1],1-rates[:,0])
            rates[:,2] = np.maximum(0,1-rates[:,:2].sum(1))
            value = (data*rates[:,:2]).sum(2)
            cost = value.max(1)[:,None]-value
            for n in (4,16,64):
                new = hist(rng,rates,n,size)
                separate = (log_beta(old)+log_beta(new)-log_beta(old+new)-log_beta(np.zeros(3))).sum(1)
                weight = np.exp(-np.logaddexp(0,-separate))
                pooled = (old+new+1)/(256+n+3)
                fresh = (new+1)/(n+3)
                adaptive = pooled + weight[:,None,None]*(fresh-pooled)
                losses = []
                for method,estimate in zip(METHODS,((old+1)/259,pooled,fresh,fresh,adaptive)):
                    v = adapt if method=='constant' else data
                    choose_price = estimate[:,0,:2]@v[:,0,:].T >= estimate[:,1,:2]@v[:,1,:].T
                    losses.append(np.where(choose_price,cost[:,0],cost[:,1]).mean(1))
                paired = losses[-1]-losses[1]
                summaries.append([size,weight.sum(),*[x.sum() for x in losses],paired.sum(),paired@paired])
    return np.array(summaries)


def main(source, blocks, size, directory):
    directory.mkdir(parents=True,exist_ok=True)
    (adapt,_),_ = components(source)
    data = additional_catalogs(source)
    total = 0
    for i in range(blocks):
        p = directory/f'block-{size}-{i}.npy'
        if not p.exists():
            result = batch(data,adapt.mean(0,keepdims=True),[20261129,41,i],size)
            np.save(p.with_suffix('.tmp.npy'),result)
            p.with_suffix('.tmp.npy').replace(p)
        total = total + np.load(p,allow_pickle=False)
    output = ROOT/'results/fresh_answers.csv'
    with output.open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['initial_rare','shift','fresh_total','logs','change_weight',*METHODS,'adaptive_minus_pool','mc_se_difference'])
        for a,(direction,shift,n) in zip(total,((d,s,n) for d in ('price','stops') for s in SHIFTS for n in (4,16,64))):
            number=a[0]
            means=a[1:-1]/number
            se=np.sqrt(max(0,a[-1]/number-means[-1]**2)/(number-1))
            writer.writerow([direction,shift,2*n,int(number),*means,se])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('cache',type=Path,help='Use a fresh directory for a changed protocol or script.')
    parser.add_argument('--blocks',type=int,default=256)
    parser.add_argument('--size',type=int,default=1024)
    args=parser.parse_args()
    main(args.source,args.blocks,args.size,args.cache)
