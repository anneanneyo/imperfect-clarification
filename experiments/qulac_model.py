"""Prepare visible question menus, run each condition once, score after completion."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import numpy as np
from qulac_first_question import read_inputs, ROOT

OUT=ROOT/'results/qulac_model'
MODEL=Path.home()/'.cache/clarification-research/models/qwen3-4b-instruct-2507-4bit'
GUIDE="Choose the single clarifying question whose answer would give the most relevant top ten search results for this search query."
EXTRA=" Consider possible complete, partial, and uninformative answers to each question, how likely they are, and what each would change about the documents retrieved."
FORMAT=" Return only the integer position of the chosen question."


def visible_and_scores(answers,archive):
    if hashlib.sha256(answers.read_bytes()).hexdigest()!='da3c775efcb88e0cb48a530445812ee2a896d36b443459c7847cfdcef8024838':
        raise ValueError('Qulac version mismatch')
    if hashlib.sha256(archive.read_bytes()).hexdigest()!='f32a7aaa19c8fbd4a4157c8661b8e90b1a1678eb7bf62d48256ba40947a4488f':
        raise ValueError('Retrieval metrics mismatch')
    rows=read_inputs(answers,archive)
    data=json.loads(answers.read_text())
    public={}
    for i,key in data['topic_facet_question_id'].items():
        topic,_,q=key.split('-')
        if q.isdigit():
            public[int(topic),int(q)]=(data['topic'][i],data['question'][i])
    values={}
    for t,q,_,_,score in rows:
        values.setdefault(t,{}).setdefault(q,[]).append(score)
    menus=[]
    for t,questions in sorted(values.items()):
        ids=sorted(questions,key=lambda q:hashlib.sha256(f'qulac-order-v1/{t}/{q}'.encode()).digest())
        menus.append(dict(topic=t,query=public[t,ids[0]][0],questions=[[q,public[t,q][1]] for q in ids]))
    assert len(menus)==186 and sum(len(m['questions']) for m in menus)==2462
    return menus,values


def run(menus):
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    import mlx.core as mx
    from mlx_lm import load,generate
    from mlx_lm.sample_utils import make_sampler
    mx.random.seed(20261129)
    manifest=json.loads((ROOT/'results/userbench_executor_e027/input_manifest.json').read_text())
    from run_executor_e027 import sha
    for name,wanted in manifest['model_files'].items():
        assert sha(MODEL/name)==wanted
    model,tok=load(str(MODEL),trust_remote_code=False)
    path=OUT/'choices.jsonl'
    ledger=OUT/'started.jsonl'
    started={tuple(json.loads(line)) for line in ledger.read_text().splitlines()} if ledger.exists() else set()
    with ledger.open('a') as attempts,path.open('a') as out:
        for m in menus:
            for reverse in (False,True):
                choices=m['questions'][::-1] if reverse else m['questions']
                text=json.dumps({'search_query':m['query'],'candidates':{str(i):q[1] for i,q in enumerate(choices,1)}},ensure_ascii=False)
                for extra in (False,True):
                    key=m['topic'],reverse,extra
                    if key in started:
                        continue
                    attempts.write(json.dumps(key)+'\n');attempts.flush()
                    messages=[{'role':'system','content':GUIDE+(EXTRA if extra else '')+FORMAT},{'role':'user','content':text}]
                    prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                    raw=generate(model,tok,prompt=tok.encode(prompt,add_special_tokens=False),max_tokens=12,sampler=make_sampler(temp=0),verbose=False)
                    out.write(json.dumps(dict(key=key,raw=raw,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))+'\n')
                    out.flush()
                    mx.clear_cache()


def score(menus,values):
    with (ROOT/'results/qulac_first_question.csv').open() as f:
        old={int(r['topic']):r for r in csv.DictReader(f)}
    output={}
    for line in (OUT/'choices.jsonl').read_text().splitlines():
        item=json.loads(line)
        key=tuple(item['key'])
        assert key not in output
        output[key]=item['raw'].strip()
    records=[]
    for menu in menus:
        t=menu['topic']
        row=dict(topic=t,direct_regression=old[t]['direct'],uniform=old[t]['uniform'])
        for rev in (False,True):
            questions=menu['questions'][::-1] if rev else menu['questions']
            for ex in (False,True):
                name=('aware' if ex else 'plain')+('_reverse' if rev else '_forward')
                raw=output[t,rev,ex]
                position=int(raw) if re.fullmatch('[0-9]+',raw) else 0
                q=questions[position-1][0] if 1<=position<=len(questions) else None
                row[name+'_id']=q
                row[name]=float(np.mean(values[t][q])) if q is not None else 0
        records.append(row)
    assert len(output)==4*len(menus)
    with (OUT/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n');w.writeheader();w.writerows(records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','score'])
    p.add_argument('cache',type=Path)
    a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    menu_file=a.cache/'qulac_public_menus_v1.json'
    if a.action=='run':
        run(json.loads(menu_file.read_text()))
    else:
        menus,values=visible_and_scores(a.cache/'qulac.json',a.cache/'eval.tgz')
        if a.action=='prepare':
            menu_file.write_text(json.dumps(menus,ensure_ascii=False))
        else:
            assert menus==json.loads(menu_file.read_text())
            score(menus,values)
