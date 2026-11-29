"""Exact expected performance over pairs of independent multinomial calibration logs."""
import argparse
import csv
from math import comb
from pathlib import Path

import numpy as np

from flight_catalogs import ROOT, MODES, checked_json, catalog_id, gain, response_channel
import json


def components(source):
    hashes = json.loads((ROOT / "results/limited_feedback_pilot/summary.json").read_text())["hashes"]
    splits = checked_json(ROOT / "results/learn_question_value/splits.json", hashes["splits"])
    train = checked_json(source / "train.json", hashes["train"])
    test = checked_json(source / "eval.json", hashes["eval"])
    profiles = np.array([train[i]["reward_function"] for i in splits["prior_fit_record_ids"]])
    channels = [response_channel(np.sign(profiles[:, j]).astype(int), e, p)
                for j in (7, 6) for e, p in ((1, 0), (0, 1))]
    groups = []
    ids = set()
    for records, specs in [(train, splits["tasks"]["validation"][:72]), (test, splits["tasks"]["holdout"])]:
        values, risks = [], []
        for spec in specs:
            options = records[spec["record"]]["rounds"][-1]["options"]
            digest = catalog_id(options)
            assert digest == spec["hash"] and digest not in ids
            ids.add(digest)
            scores = profiles @ np.array(options).T
            values.append([gain(scores, channel) for channel in channels])
            risks.append(scores.max(1).mean() - scores.mean(0).max())
        groups.append((np.array(values).reshape(-1, 2, 2), np.array(risks)))
    return groups


def distribution(n, rates):
    e, p = rates
    counts, mass = [], []
    for i in range(n + 1):
        for j in range(n - i + 1):
            k = n - i - j
            prob = comb(n, i) * comb(n-i, j) * e**i * p**j * (1-e-p)**k
            if prob:
                counts.append([(i+1)/(n+3), (j+1)/(n+3)])
                mass.append(prob)
    assert abs(sum(mass)-1) < 1e-12
    return np.array(counts), np.array(mass)


def price_probability(values, logs):
    (counts_a, mass_a), (counts_b, mass_b) = logs
    a, b = counts_a @ values[0], counts_b @ values[1]
    order = np.argsort(b)
    cumulative = np.r_[0., mass_b[order].cumsum()]
    return mass_a @ cumulative[np.searchsorted(b[order], a + 1e-12, side="right")]


def main(source):
    (adapt, _), (test, risk) = components(source)
    previous = list(csv.DictReader((ROOT / "results/flight_catalogs.csv").open()))
    rows = []
    for mode, rates in MODES.items():
        if mode == "full":
            continue
        actual = risk[:, None] - (test * rates).sum(2)
        reference = [[float(r["price"]), float(r["stops"])] for r in previous if r["mode"] == mode]
        np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=0)
        for n in (0, 1, 4, 16, 32):
            logs = [distribution(n, rate) for rate in rates]
            local = np.array([price_probability(v, logs) for v in test])
            fixed = price_probability(adapt.mean(0), logs)
            def loss(prob):
                return (prob * actual[:, 0] + (1-prob) * actual[:, 1]).mean()
            oracle = actual.min(1).mean()
            assert min(loss(local), loss(fixed)) >= oracle - 1e-10
            rows.append(dict(mode=mode, observations=2*n, catalog=loss(local), constant=loss(fixed),
                             constant_minus_catalog=loss(fixed)-loss(local), oracle=oracle,
                             assume_full=loss(test[:,0,0] >= test[:,1,0])))
    with (ROOT / "results/flight_calibration.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    main(parser.parse_args().source)
