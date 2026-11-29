"""Sensitivity to synthetic answer withholding using the authors' paired search outcomes."""
import argparse
import csv
import json
import tarfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from qulac_first_question import ROOT,DataReader
from clariq_model import dataset
from question_robustness import save


def pairs(cache,source):
    public=json.loads((cache/'qulac_public_menus_v1.json').read_text())
    raw=json.loads((cache/'qulac.json').read_text())
    allowed={(m['topic'],q) for m in public for q,_ in m['questions']}
    with tarfile.open(cache/'eval.tgz') as tar:
        metric=DataReader(tar.extractfile('eval_hist012_dict.pkl')).load()['NDCG10']
    groups=defaultdict(lambda:defaultdict(dict))
    for i,key in raw['topic_facet_question_id'].items():
        t,f,q=key.split('-')
        if q.isdigit() and (int(t),int(q)) in allowed and raw['answer'][i] and key+'-1' in metric:
            groups[int(t)][int(q)][f]=(metric[key+'-0'],metric[key+'-1'])
    result={'qulac':{t:{q:np.array(list(table.values())).mean(0) for q,table in qs.items()}
                     for t,qs in groups.items()}}
    assert len(allowed)==sum(len(qs) for qs in result['qulac'].values())
    del metric
    menus,values=dataset(cache,source)
    facet={}
    for file in ('train.tsv','dev.tsv'):
        with (source/file).open() as f:
            for r in csv.DictReader(f,delimiter='\t'):
                facet[int(r['topic_id'])]=r['facet_id']
    with (source/'single_turn_train_eval.pkl').open('rb') as handle:
        metric=DataReader(handle).load()['NDCG10']
    result['clariq']={}
    for m in menus:
        t=m['topic']
        by_q={}
        for q,_ in m['questions']:
            entry=metric[facet[t]][f'Q{q:05d}']
            assert abs(entry['with_answer']-values[t][q])<1e-12
            by_q[q]=np.array([entry['no_answer'],entry['with_answer']])
        result['clariq'][t]=by_q
    return result


def main(cache,source):
    rows=[]
    for group,tables in pairs(cache,source).items():
        for t,table in sorted(tables.items()):
            scores=np.array(list(table.values()))
            full=np.flatnonzero(scores[:,1]>=scores[:,1].max()-1e-12)
            for probability in (0,.25,.5,.75,1):
                y=scores@np.array([1-probability,probability])
                best=np.flatnonzero(y>=y.max()-1e-12)
                control=probability*scores[:,1]+(1-probability)*scores[:,0].mean()
                assert control.max()-control[full].max()<1e-12
                excess=max(0,y.max()-y[full].max())
                rows.append(dict(dataset=group,topic=t,answer_probability=probability,
                                 questions=len(y),full_ties=len(full),actual_ties=len(best),
                                 disjoint=int(not np.intersect1d(full,best).size),excess=excess,
                                 no_answer_range=np.ptp(scores[:,0]),uniform=y.mean(),best=y.max()))
    save('search_reply_availability.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('source',type=Path)
    a=p.parse_args()
    main(a.cache,a.source)
