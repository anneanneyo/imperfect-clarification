"""Candidate-text comparison on Qulac and interval dominance on flight catalogs."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from flight_calibration import MODES, components, checked_json, catalog_id, gain, response_channel
from qulac_first_question import ROOT, fit, read_inputs

STOP = set("a an the is are was were do does did would could can you your to of for with in on or and what which how about want looking interested information know like find some any more me i".split())


def save(name, rows):
    with (ROOT / "results" / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def search(answers, archive):
    raw = json.loads(answers.read_text())
    tokens = lambda text: set(re.findall("[a-z]+", text.lower())) - STOP
    words = {}
    for i, key in raw["topic_facet_question_id"].items():
        topic, _, q = key.split("-")
        if q.isdigit():
            words[int(topic), int(q)] = tokens(raw["question"][i]) - tokens(raw["topic"][i])
    topic, q, x, _, y = map(np.array, zip(*read_inputs(answers, archive)))
    with (ROOT / "results/qulac_first_question.csv").open() as file:
        previous = {int(r["topic"]):r for r in csv.DictReader(file)}
    blocks = {}
    for t in sorted(set(topic)):
        ids = np.unique(q[topic == t])
        bags = [words[t,j] for j in ids]
        designs, scores = [], []
        for j,b in zip(ids,bags):
            idx = (topic == t) & (q == j)
            overlaps = np.array([len(b & c)/max(1,len(b | c)) for k,c in zip(ids,bags) if k!=j])
            designs.append([*x[idx][0],overlaps.mean(),overlaps.max(),overlaps.std(),(overlaps>0).mean()])
            scores.append(y[idx].mean())
        blocks[t] = np.array(designs), np.array(scores)
    rows = []
    for k in range(5):
        train = [b for t,b in blocks.items() if int(previous[t]["fold"])!=k]
        X = np.vstack([a-a.mean(0) for a,b in train])
        Y = np.concatenate([b-b.mean() for a,b in train])
        weights = [fit(X[:,:d],Y,True) for d in (X.shape[1]-4,X.shape[1])]
        for t,(a,b) in blocks.items():
            if int(previous[t]["fold"])==k:
                old = previous[t]
                out = [b[np.argmax(a[:,:len(v)]@v)] for v in weights]
                rows.append(dict(topic=t,fold=k,direct=float(old["direct"]),centered=out[0],context=out[1]))
    save("qulac_candidate_context.csv",rows)
    for baseline in ("direct","centered"):
        d = np.array([r["context"]-r[baseline] for r in rows])
        folds = [np.mean([v for r,v in zip(rows,d) if r["fold"]==k]) for k in range(5)]
        print(baseline, d.mean(),np.quantile(np.random.default_rng(29).choice(d,(10000,len(d))).mean(1),[.025,.975]),folds)


def bounds(rates, radius):
    e,p = rates
    a,b = max(0,e-radius),min(1,e+radius)
    c,d = max(0,p-radius),min(1,p+radius)
    vertices = [(x,y) for x in (a,b) for y in (c,d)] + [(x,1-x) for x in (a,b)] + [(1-y,y) for y in (c,d)]
    return np.array([(x,y) for x,y in vertices if a-1e-12<=x<=b+1e-12 and c-1e-12<=y<=d+1e-12 and x+y<=1+1e-12])


def additional_catalogs(data):
    hashes = json.loads((ROOT/"results/limited_feedback_pilot/summary.json").read_text())["hashes"]
    splits = checked_json(ROOT/"results/learn_question_value/splits.json", hashes["splits"])
    train = checked_json(data/"train.json", hashes["train"])
    profiles = np.array([train[i]["reward_function"] for i in splits["prior_fit_record_ids"]])
    specs = splits["tasks"]["validation"][72:]
    used = splits["tasks"]["holdout"] + splits["tasks"]["validation"][:72]
    assert len(specs)==73 and not {s["hash"] for s in specs}.intersection(s["hash"] for s in used)
    values = []
    for spec in specs:
        options = train[spec["record"]]["rounds"][-1]["options"]
        assert catalog_id(options)==spec["hash"]
        scores = profiles @ np.array(options).T
        values.append([[gain(scores,response_channel(np.sign(profiles[:,j]).astype(int),e,p))
                        for e,p in ((1,0),(0,1))] for j in (7,6)])
    return np.array(values)


def flights(values, group, adaptation):
    rows = []
    for mode,rates in list(MODES.items())[1:]:
        constant = np.sum(adaptation * np.array(rates), axis=2).mean(0).argmax()
        for radius in (.05,.10,.20):
            for i,v in enumerate(values):
                old = v[:,0].argmax()
                gains = [bounds(r,radius)@g for r,g in zip(rates,v)]
                floor = gains[1-old].min()-gains[old].max()
                switch = floor>1e-10
                expected = np.sum(v*np.array(rates),axis=1)
                benefit = expected[1-old]-expected[old] if switch else 0.
                assert benefit+1e-10 >= (floor if switch else 0.)
                floor_fixed = gains[1-constant].min() - gains[constant].max()
                away = floor_fixed > 1e-10
                rows.append(dict(constant=int(constant), fixed_switch=int(away), fixed_floor=max(0.,floor_fixed) if away else 0., fixed_delta=expected[1-constant]-expected[constant] if away else 0., catalog_index=i,mode=mode,radius=radius,switch=int(switch),
                                 guaranteed=floor if switch else 0.,nominal=benefit, policy_gain=expected[1-old if switch else old], price=expected[0], stops=expected[1]))
            subset = rows[-len(values):]
            print(mode,radius,sum(r["switch"] for r in subset),*[np.mean([r[k] for r in subset]) for k in ("guaranteed","nominal")])
    save(f"flight_interval_{group}.csv",rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("answers","scores","flights"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    search(args.answers,args.scores)
    (adaptation,_),(development,_) = components(args.flights)
    flights(development, "development", adaptation)
    flights(additional_catalogs(args.flights), "additional", adaptation)
