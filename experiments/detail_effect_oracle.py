"""Replay frozen choices with the measured effect of reply details."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from detail_effect import ARCHIVES, OUTPUT as EFFECT_OUTPUT, PREVIOUS, ROOT, predictions
from forum_replies import read_measurements
from forum_transfer import paired
from same_corpus_retrieval import DISCOUNTS, winners
from semantic_replies import cases_from

OUTPUT = ROOT / "results/detail_effect_oracle"
METHODS = (
    "direct", "learned_effect", "known_label_predicted_effect", "known_effect_with_probability",
    "known_effect", "known_before", "known_before_and_effect", "best_full",
)


def frozen_rows(filename: str) -> list[dict]:
    with gzip.open(EFFECT_OUTPUT / filename, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def rank_values(labels: list[dict]) -> np.ndarray:
    # One accepted solution was graded. Recover its exact rank discount from the rounded CSV.
    possible = np.append(DISCOUNTS, 0)
    values = np.array([float(r["detail_only"]) for r in labels])
    distances = abs(values[:, None] - possible)
    if np.any(distances.min(axis=1) > 1e-10):
        raise ValueError("Stored detail-only scores do not match single-solution NDCG")
    return possible[distances.argmin(axis=1)]


def evaluate(cache: Path) -> list[dict]:
    frozen = json.loads((PREVIOUS / "summary.json").read_text())["model"]
    model = json.loads((EFFECT_OUTPUT / "summary.json").read_text())["model"]
    cases = {s: cases_from(cache, s) for s in ARCHIVES}
    measured = {(r["site"], r["id"]): r for r in read_measurements(cache, cases)}
    replays = defaultdict(list)
    for r in frozen_rows("labeled_replays.csv.gz"):
        if r["split"] == "test":
            replays[r["site"], int(r["post"])].append(r)

    rows = []
    for prior in frozen_rows("posts.csv.gz"):
        site, post = prior["site"], int(prior["post"])
        key = site, post
        labels = sorted(replays.get(key, ()), key=lambda r: int(r["position"]))
        complete = bool(labels) and all(r["label"] != "unclear" for r in labels)
        if complete != bool(prior["direct_detail_only"]):
            raise ValueError(f"{site}/{post}: test subset differs from the original run")
        if not complete:
            continue
        item = measured[key]
        if [int(r["position"]) for r in labels] != list(range(len(item["menu"]))) or any(
            int(r["comment"]) != candidate["comment"]
            for r, candidate in zip(labels, item["menu"], strict=True)
        ):
            raise ValueError(f"{site}/{post}: labels don't match the original candidates")
        before, full = item["before"], item["after"]
        details_only = rank_values(labels)
        has_detail = np.array([r["label"] == "detail" for r in labels])
        delta = details_only - before
        if np.any(abs(delta[~has_detail]) > 1e-12):
            raise ValueError(f"{site}/{post}: change from a reply without a marked detail")
        for column, scores in (("before", before), ("after", full)):
            if not np.allclose(scores, [float(r[column]) for r in labels], atol=1e-10, rtol=0):
                raise ValueError(f"{site}/{post}: frozen observations differ")

        saved, probability, predicted = predictions(item, frozen, model)
        base = (item["inputs"]["ridge_bm25"] / frozen["scale"]) @ frozen["before"]
        choices = {
            "direct": saved["direct"],
            "learned_effect": saved["learned_effect"],
            "known_label_predicted_effect": winners(base + has_detail * predicted),
            "known_effect_with_probability": winners(base + probability * delta),
            "known_effect": winners(base + delta),
            "known_before": winners(before),
            "known_before_and_effect": winners(details_only),
            "best_full": winners(full),
        }
        row = {"site": site, "post": post, "group": int(prior["group"]), "pairs": len(labels)}
        for name, mask in choices.items():
            row[name] = float(full[mask].mean())
            row[name + "_detail_only"] = float(details_only[mask].mean())
        for name in ("direct", "learned_effect"):
            for col in (name, name + "_detail_only"):
                if abs(row[col] - float(prior[col])) > 1e-10:
                    raise ValueError(f"{site}/{post}: {col} differs from the frozen comparison")
        for name in METHODS[1:]:
            row[name + "_switches_direct"] = int(not np.array_equal(choices[name], choices["direct"]))
        rows.append(row)
    return rows


def summarize(rows: list[dict], suffix: str) -> dict:
    return {
        "means": {name: float(np.mean([r[name + suffix] for r in rows])) for name in METHODS},
        "vs_direct": {name: paired(rows, name + suffix, "direct" + suffix) for name in METHODS[1:]},
        "effect_only_vs_learned": paired(rows, "known_effect_with_probability" + suffix,
                                        "learned_effect" + suffix),
        "measured_vs_predicted_with_known_label": paired(rows, "known_effect" + suffix,
                                                         "known_label_predicted_effect" + suffix),
        "remove_probability": paired(rows, "known_effect" + suffix, "known_effect_with_probability" + suffix),
        "replace_predicted_before": paired(rows, "known_before_and_effect" + suffix, "known_effect" + suffix),
        "effect_with_known_before": paired(rows, "known_before_and_effect" + suffix, "known_before" + suffix),
    }


def run(cache: Path) -> dict[str, str]:
    rows = evaluate(cache)
    summary = {
        "posts": len(rows), "replies": sum(r["pairs"] for r in rows),
        "full_reply": summarize(rows, ""),
        "detail_only": summarize(rows, "_detail_only"),
        "switches_direct": {name: sum(r[name + "_switches_direct"] for r in rows) for name in METHODS[1:]},
    }
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return {"summary.json": json.dumps(summary, indent=2) + "\n", "posts.csv": stream.getvalue()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, result in run(args.cache).items():
        path = OUTPUT / name
        if args.verify:
            if path.read_text() != result:
                raise ValueError(f"{path} differs from the stored result")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as file:
                file.write(result)
