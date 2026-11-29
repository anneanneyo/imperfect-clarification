"""Single-pass joint value forecasts with matched candidate-level baselines."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import numpy as np
from qulac_model import MODEL, visible_and_scores
from clariq_model import dataset
from qulac_first_question import ROOT

OUT=ROOT/'results/question_value_prompt'
SYSTEM="""You are evaluating one possible clarifying question for a search engine. The user has a specific search intent behind the initial query. After one question the engine retrieves ten documents, using the original query, question and user reply. Assess this candidate before seeing any reply. Return exactly a JSON array of four integers, each 0 to 100, in this order:
1. Your direct overall prediction of the relevance of the resulting top ten documents.
2. Probability that the user gives a sufficiently informative reply to narrow the intent.
3. Predicted top ten relevance conditional on a sufficiently informative reply.
4. Predicted top ten relevance conditional on an incomplete, ambiguous or uninformative reply.
For relevance, 0 means completely irrelevant and 100 means ideal. Return only the array."""


def public_menus(cache):
    groups={}
    for name in ('qulac','clariq'):
        menus=json.loads((cache/(name+'_public_menus_v1.json')).read_text())
        if name=='qulac':
            menus=sorted(menus,key=lambda m:hashlib.sha256(f"qulac-value-v1/{m['topic']}".encode()).digest())[:80]
        groups[name]=menus
    return groups


def run(cache):
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler
    from run_executor_e027 import sha
    for filename,wanted in json.loads((ROOT/'results/userbench_executor_e027/input_manifest.json').read_text())['model_files'].items():
        assert sha(MODEL/filename)==wanted
    mx.random.seed(20261129)
    model,tok=load(str(MODEL),trust_remote_code=False)
    OUT.mkdir(exist_ok=True)
    ledger=OUT/'started.jsonl'
    started={tuple(json.loads(s)) for s in ledger.read_text().splitlines()} if ledger.exists() else set()
    jobs=[]
    for name,menus in public_menus(cache).items():
        for m in menus:
            for q,question in m['questions']:
                jobs.append(((name,m['topic'],q),m['query'],question))
    with ledger.open('a') as starts,(OUT/'answers.jsonl').open('a') as out:
        pending = [job for job in jobs if job[0] not in started]
        for start in range(0, len(pending), 8):
            batch = pending[start:start + 8]
            prompts = []
            for key, query, question in batch:
                text = json.dumps(dict(initial_query=query, clarifying_question=question), ensure_ascii=False)
                messages = [dict(role='system', content=SYSTEM), dict(role='user', content=text)]
                prompts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
                starts.write(json.dumps(key) + '\n')
            starts.flush()
            ids = [tok.encode(prompt, add_special_tokens=False) for prompt in prompts]
            response = batch_generate(model, tok, ids, max_tokens=40, sampler=make_sampler(temp=0))
            for (key, _, _), prompt, raw in zip(batch, prompts, response.texts, strict=True):
                record = dict(key=key, raw=raw, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
                out.write(json.dumps(record) + '\n')
            out.flush()
            mx.clear_cache()


def score(cache,source):
    records=[json.loads(s) for s in (OUT/'answers.jsonl').read_text().splitlines()]
    observed={tuple(r['key']):r['raw'] for r in records}
    menus=public_menus(cache)
    planned = {(name, m['topic'], q) for name, ms in menus.items() for m in ms for q, _ in m['questions']}
    attempts = [tuple(json.loads(line)) for line in (OUT/'started.jsonl').read_text().splitlines()]
    assert len(attempts) == len(planned) and set(attempts) == planned
    assert len(observed) == len(records) and observed.keys() <= planned
    rows=[]
    for name,ms in menus.items():
        if name=='qulac':
            _,values=visible_and_scores(cache/'qulac.json',cache/'eval.tgz')
        else:
            _,values=dataset(cache,source)
        for m in ms:
            t=m['topic']
            scores=[]; gold=[]
            valid=0
            missing=0
            for q,_ in m['questions']:
                gold.append(float(np.mean(values[t][q])))
                try:
                    raw = observed.get((name, t, q))
                    missing += raw is None
                    a=json.loads(raw) if raw is not None else None
                except ValueError:
                    a=None
                if not isinstance(a,list) or len(a)!=4 or not all(type(x) is int and 0<=x<=100 for x in a):
                    scores.append([-1,-1,-1])
                    continue
                direct,p,good,weak=a
                valid+=1
                scores.append([direct,good,p*good+(100-p)*weak])
            row=dict(dataset=name,topic=t,candidates=len(gold),valid=valid,missing=missing,uniform=np.mean(gold))
            for col,label in enumerate(('direct','ideal','weighted')):
                x=np.array(scores)[:,col]
                top=x==x.max()
                row[label]=np.mean(np.array(gold)[top]) if valid else 0.
                row['ties_'+label]=int(top.sum()) if valid else 0
            rows.append(row)
    with (OUT/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['run','score'])
    p.add_argument('cache',type=Path)
    p.add_argument('source',type=Path)
    a=p.parse_args()
    if a.action=='run':
        run(a.cache)
    else:
        score(a.cache,a.source)
