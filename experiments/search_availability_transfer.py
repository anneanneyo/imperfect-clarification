"""Predict rankings for 50% answer availability, using only public question features."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from qulac_first_question import features, fit
from qulac_reply_availability import pairs
from question_robustness import save
from search_policy_summary import compare


def fold(topic):
    return int(hashlib.sha256(f"qulac-v1/{topic}".encode()).hexdigest(), 16) % 5


def run(cache, source):
    datasets = {}
    for name, tables in pairs(cache, source).items():
        menus = json.loads((cache / (name + "_public_menus_v1.json")).read_text())
        topics = {}
        for menu in menus:
            topic = menu["topic"]
            questions = menu["questions"]
            x = np.array([features(menu["query"], text) for _, text in questions])
            y = np.array([tables[topic][qid] for qid, _ in questions])
            topics[topic] = (x - x.mean(axis=0), y)
        datasets[name] = topics

    rows = []
    for split in range(6):
        external = split == 5
        training = [data for t, data in datasets["qulac"].items() if external or fold(t) != split]
        train_x = np.concatenate([x for x, _ in training])
        train_y = np.concatenate([y - y.mean(axis=0) for _, y in training])
        # The intercept column is identically zero after centering.
        weights = fit(train_x[:, 1:], train_y, correction=True)
        direct = fit(train_x[:, 1:], train_y.mean(axis=1), correction=True)
        assert np.allclose(weights.mean(axis=1), direct, atol=1e-12, rtol=0)
        name = "clariq" if external else "qulac"
        for topic, (x, y) in datasets[name].items():
            if not external and fold(topic) != split:
                continue
            pred = x[:, 1:] @ weights
            true = y.mean(axis=1)
            row = dict(dataset=name, topic=topic, uniform=true.mean(), best=true.max())
            choices = []
            for label, forecast in (("full", pred[:, 1]), ("mixed", pred.mean(axis=1))):
                top = forecast >= forecast.max() - 1e-12
                row[label] = true[top].mean()
                choices.append(top)
            row["changed"] = int(not (choices[0] & choices[1]).any())
            rows.append(row)
    save("search_availability_transfer.csv", rows)
    for name in datasets:
        group = [r for r in rows if r["dataset"] == name]
        values = {k: np.array([r[k] for r in group]) for k in ("full", "mixed", "uniform", "best")}
        print(name, len(group), "changed", sum(r["changed"] for r in group))
        for k, v in values.items():
            print(k, v.mean())
        for k in ("full", "uniform"):
            print("mixed minus", k, compare(values["mixed"], values[k]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    run(args.cache, args.source)
