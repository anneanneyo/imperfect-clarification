"""Apply frozen Qulac prompts to ClariQ's additional scored one-facet topics."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
import qulac_model as model
from qulac_first_question import DataReader, ROOT

OUT=ROOT/'results/clariq_model'


def dataset(cache,source):
    with (source/'single_turn_train_eval.pkl').open('rb') as f:
        metrics=DataReader(f).load()['NDCG10']
    qulac=json.loads((cache/'qulac.json').read_text())
    norm=lambda text: ' '.join(re.findall('[a-z0-9]+',text.lower()))
    old_ids=set(map(int,qulac['topic_id'].values()))
    old_text=set(map(norm,qulac['topic'].values()))
    candidates=defaultdict(dict)
    facet_by_topic={}
    for filename in ('train.tsv','dev.tsv'):
        with (source/filename).open() as f:
            for r in csv.DictReader(f,delimiter='\t'):
                t=int(r['topic_id'])
                if t in old_ids or norm(r['initial_request']) in old_text or not r['answer'].strip() or not r['question'].strip():
                    continue
                facet,q=r['facet_id'],r['question_id']
                assert facet_by_topic.setdefault(t,facet)==facet
                if q not in metrics[facet]:
                    continue
                entry=(r['initial_request'],r['question'],metrics[facet][q]['with_answer'])
                previous=candidates[t].setdefault(int(q[1:]),entry)
                assert previous==entry
    menus,values=[],{}
    for t,options in sorted(candidates.items()):
        if len(options)<2:
            continue
        ids=sorted(options,key=lambda q:hashlib.sha256(f'qulac-order-v1/{t}/{q}'.encode()).digest())
        menus.append(dict(topic=t,query=options[ids[0]][0],questions=[[q,options[q][1]] for q in ids]))
        values[t]={q:options[q][2] for q in ids}
    return menus,values


def main(action,cache,source):
    OUT.mkdir(exist_ok=True)
    public=cache/'clariq_public_menus_v1.json'
    if action=='run':
        model.OUT=OUT
        model.run(json.loads(public.read_text()))
        return
    menus,values=dataset(cache,source)
    if action=='prepare':
        public.write_text(json.dumps(menus,ensure_ascii=False))
        print(len(menus),'topics;',sum(map(len,values.values())),'questions')
        return
    assert json.loads(public.read_text())==menus
    responses=[json.loads(line) for line in (OUT/'choices.jsonl').read_text().splitlines()]
    raw={tuple(r['key']):r['raw'].strip() for r in responses}
    assert len(raw)==len(responses)==4*len(menus)
    rows=[]
    for m in menus:
        t=m['topic']
        row=dict(topic=t,uniform=np.mean(list(values[t].values())))
        for rev in (False,True):
            qs=m['questions'][::-1] if rev else m['questions']
            for extra in (False,True):
                text=raw[t,rev,extra]
                i=int(text) if re.fullmatch('[0-9]+',text) else 0
                q=qs[i-1][0] if 1<=i<=len(qs) else None
                name=('aware' if extra else 'plain')+('_reverse' if rev else '_forward')
                row[name+'_id']=q
                row[name]=values[t][q] if q is not None else 0
        rows.append(row)
    with (OUT/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','score'])
    p.add_argument('cache',type=Path)
    p.add_argument('source',type=Path)
    a=p.parse_args()
    main(a.action,a.cache,a.source)
