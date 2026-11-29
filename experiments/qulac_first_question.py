"""Topic-held-out question selection using pinned Qulac answers and retrieval scores."""
import argparse
import csv
import hashlib
import json
import pickle
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MARKER = re.compile(r"\b(?:i don'?t know|i do not know|not sure)\b")
STARTS = "are is do does did would could can what which how where when who why".split()


class DataReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("numpy.core.multiarray", "scalar"):
            return np.core.multiarray.scalar
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        raise ValueError(f"Unexpected type: {module}.{name}")


def features(topic, question):
    words = re.findall(r"[a-z]+", question.lower())
    query = set(re.findall(r"[a-z]+", topic.lower()))
    common = len(query.intersection(words))
    return [1, len(words)/10, len(query)/5, common/max(len(query), 1),
            common/max(len(words), 1), int("or" in words),
            *[int(words[:1] == [start]) for start in STARTS]]


def read_inputs(data, archive):
    raw = json.loads(data.read_text())
    with tarfile.open(archive) as packed:
        scores = DataReader(packed.extractfile("eval_hist012_dict.pkl")).load()["NDCG10"]
    facets = defaultdict(set)
    candidates = defaultdict(lambda: defaultdict(set))
    for i, key in raw["topic_facet_question_id"].items():
        topic, facet, qid = key.split("-")
        topic = int(topic)
        facets[topic].add(facet)
        answer = raw["answer"][i]
        if answer and key+"-1" in scores:
            candidates[topic, int(qid)][facet].add((raw["topic"][i], raw["question"][i],
                                                    answer, scores[key+"-1"]))
    rows = []
    for (topic, question), by_facet in sorted(candidates.items()):
        if by_facet.keys() != facets[topic] or any(len(v)!=1 for v in by_facet.values()):
            continue
        items = [next(iter(v)) for v in by_facet.values()]
        if len({(t,q) for t,q,_,_ in items}) != 1:
            continue
        for t,q,a,y in items:
            rows.append((topic, question, features(t,q), int(bool(MARKER.search(a.lower()))), y))
    eligible = {t for t in facets if len({q for topic,q,*_ in rows if topic==t})>=2}
    return [r for r in rows if r[0] in eligible]


def fit(x, y, correction=False):
    penalty = 10*np.eye(x.shape[1])
    if not correction:
        penalty[0,0] = 0
    return np.linalg.solve(x.T@x + penalty, x.T@y)


def evaluate(rows):
    topic, q, x, z, y = map(np.array, zip(*rows))
    fold = np.array([int(hashlib.sha256(f"qulac-v1/{t}".encode()).hexdigest(),16)%5 for t in topic])
    records = []
    for k in range(5):
        train = fold != k
        base = fit(x[train], y[train])
        freq = fit(x[train], z[train])
        residual = y - x@base
        corrections = [fit(x[train & (z==j)], residual[train & (z==j)], True) for j in (0,1)]
        for t in sorted(set(topic[~train])):
            idx = topic==t
            design = x[idx]
            chance = np.clip(design@freq, 0, 1)
            direct = design@base
            mixed = direct + (1-chance)*(design@corrections[0]) + chance*(design@corrections[1])
            ids, first = np.unique(q[idx], return_index=True)
            values = np.array([y[idx][q[idx]==j].mean() for j in ids])
            a,b = direct[first].argmax(), mixed[first].argmax()
            records.append(dict(topic=int(t), fold=k, questions=len(ids), uniform=values.mean(),
                                best_observed=values.max(), direct=values[a], mixed=values[b], direct_id=ids[a], mixed_id=ids[b],
                                brier=np.mean((chance-z[idx])**2),
                                base_brier=np.mean((z[train].mean()-z[idx])**2)))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers",type=Path)
    parser.add_argument("archive",type=Path)
    args = parser.parse_args()
    rows = read_inputs(args.answers,args.archive)
    records = evaluate(rows)
    with (ROOT/"results/qulac_first_question.csv").open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=records[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("rows, markers, topics, candidates:",len(rows),sum(r[3] for r in rows),len(records),sum(r["questions"] for r in records))
    for key in ("uniform","direct","mixed","brier","base_brier"):
        print(key,np.mean([r[key] for r in records]))
    d = np.array([r["mixed"]-r["direct"] for r in records])
    print("changes, better, worse:",sum(r["direct_id"]!=r["mixed_id"] for r in records),sum(d>0),sum(d<0))
    print("diff and 95% interval:",d.mean(),np.quantile(np.random.default_rng(29).choice(d,(10000,len(d))).mean(axis=1),[.025,.975]))
