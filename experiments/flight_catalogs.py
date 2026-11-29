"""Two questions on the frozen E002 development catalogs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from learn_question_value import catalog_id, gain, response_channel

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-10
MODES = {
    "full": ((1, 0), (1, 0)),
    "unknown_equal": ((.5, 0), (.5, 0)),
    "partial_equal": ((.5, .25), (.5, .25)),
    "price_less": ((.25, .25), (.75, .25)),
    "stops_less": ((.75, .25), (.25, .25)),
}


def checked_json(path, digest):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"Unexpected data version: {path}")
    return json.loads(contents)


def winners(values):
    return np.flatnonzero(values <= min(values) + TOL)


def evaluate(source):
    hashes = json.loads((ROOT / "results/limited_feedback_pilot/summary.json").read_text())["hashes"]
    splits = checked_json(ROOT / "results/learn_question_value/splits.json", hashes["splits"])
    train = checked_json(source / "train.json", hashes["train"])
    evaluation = checked_json(source / "eval.json", hashes["eval"])
    profiles = np.array([train[i]["reward_function"] for i in splits["prior_fit_record_ids"]])
    rows = []
    for spec in splits["tasks"]["holdout"]:
        options = evaluation[spec["record"]]["rounds"][-1]["options"]
        assert catalog_id(options) == spec["hash"]
        scores = profiles @ np.array(options).T
        regret = scores.max(axis=1)[:, None] - scores
        immediate = regret.mean(axis=0).min()
        for mode, rates in MODES.items():
            losses = []
            for index, (exact, partial) in zip([7, 6], rates):
                channel = response_channel(np.sign(profiles[:, index]).astype(int), exact, partial)
                loss = (channel.T @ regret).min(axis=1).sum() / len(profiles)
                assert abs(immediate - loss - gain(scores, channel)) < TOL
                losses.append(loss)
            losses = np.array(losses)
            if mode == "full":
                reference = losses.copy()
            if mode == "unknown_equal":
                assert np.max(abs(losses - (reference + immediate) / 2)) < TOL
            before, after = winners(reference), winners(losses)
            gap = min(losses[before]) - min(losses)
            rows.append(dict(record=spec["record"], mode=mode, no_question=immediate,
                             price=losses[0], stops=losses[1], full_tie=int(len(before)>1),
                             actual_tie=int(len(after)>1), switch=int(len(before)==len(after)==1 and before[0]!=after[0]),
                             excess=gap if gap > TOL else 0.))
    assert len(rows) == 450
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="VOI_communication/flight_rec/data")
    args = parser.parse_args()
    rows = evaluate(args.data)
    with (ROOT / "results/flight_catalogs.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        means = [np.mean([r[key] for r in subset]) for key in ("no_question", "price", "stops", "excess")]
        oracle = np.mean([min(r["price"], r["stops"]) for r in subset])
        print(mode, *[sum(r[k] for r in subset) for k in ("switch", "full_tie", "actual_tie")],
              *[round(v, 6) for v in [*means, oracle]])
