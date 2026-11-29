"""Summarize paired topic-level retrieval scores. Run after scoring each experiment."""
import argparse
import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def compare(x, y):
    difference = x - y
    rng = np.random.default_rng(20261129)
    sampled = rng.choice(difference, (10000, len(x)), replace=True).mean(axis=1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return f"{difference.mean():+.4f} [{low:+.4f}, {high:+.4f}]"


def column(rows, name):
    return np.array([float(r[name]) for r in rows])


def menu(dataset):
    with (RESULTS / (dataset + "_model") / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    scores = {}
    for rule in ("plain", "aware"):
        forward, reverse = [column(rows, rule + suffix) for suffix in ("_forward", "_reverse")]
        scores[rule] = (forward + reverse) / 2
        pairs = [(r[rule + "_forward_id"], r[rule + "_reverse_id"]) for r in rows]
        valid = [(a, b) for a, b in pairs if a and b]
        print(rule, "NDCG", scores[rule].mean(), "invalid choices",
              sum(not a for pair in pairs for a in pair), "changed after reversal",
              sum(a != b for a, b in valid), "/", len(valid))
    print("aware − plain", compare(scores["aware"], scores["plain"]))
    for order in ("forward", "reverse"):
        print(order, compare(column(rows, "aware_" + order), column(rows, "plain_" + order)))
    for baseline in ("uniform", "direct_regression"):
        if baseline in rows[0]:
            print(baseline, column(rows, baseline).mean(),
                  "aware − baseline", compare(scores["aware"], column(rows, baseline)))


def pointwise(dataset):
    with (RESULTS / "question_value_prompt" / "scores.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == dataset]
    print("valid candidates", int(column(rows, "valid").sum()), "/", int(column(rows, "candidates").sum()))
    print("empty menus", (column(rows, "valid") == 0).sum())
    print("interrupted attempts", int(column(rows, "missing").sum()))
    print("uniform", column(rows, "uniform").mean())
    for rule in ("direct", "ideal", "weighted"):
        print(rule, column(rows, rule).mean(), "tied topics", (column(rows, "ties_" + rule) > 1).sum())
    for rule in ("direct", "ideal", "uniform"):
        print("weighted −", rule, compare(column(rows, "weighted"), column(rows, rule)))
    complete = [r for r in rows if int(r["missing"]) == 0]
    if len(complete) < len(rows):
        for rule in ("direct", "ideal"):
            print(f"excluding interrupted topics (n={len(complete)}): weighted −", rule,
                  compare(column(complete, "weighted"), column(complete, rule)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", choices=("menu", "pointwise"))
    parser.add_argument("dataset", choices=("clariq", "qulac"))
    args = parser.parse_args()
    (menu if args.design == "menu" else pointwise)(args.dataset)
