"""Replay frozen forum choices with known useful-detail labels."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from forum_replies import read_measurements
from forum_transfer import paired
from same_corpus_retrieval import winners
from semantic_replies import OUTPUT, ROOT, TEST_ARCHIVES, cases_from

RESULTS = ROOT / "results/detail_oracle"
METHODS = ("direct", "semantic", "known_detail", "prioritize_detail", "best_observed")


def frozen_rows(filename: str) -> list[dict]:
    with gzip.open(OUTPUT / filename, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(cache: Path) -> list[dict]:
    frozen = json.loads((OUTPUT / "summary.json").read_text())["model"]
    cases = {site: cases_from(cache, site) for site in TEST_ARCHIVES}
    measured = {(r["site"], r["id"]): r for r in read_measurements(cache, cases)}
    replays = defaultdict(list)
    for row in frozen_rows("labeled_replays.csv.gz"):
        if row["split"] == "test":
            replays[row["site"], int(row["post"])].append(row)

    rows = []
    for prior in frozen_rows("posts.csv.gz"):
        site, post = prior["site"], int(prior["post"])
        labels = sorted(replays[site, post], key=lambda r: int(r["position"]))
        complete = bool(labels) and all(r["label"] != "unclear" for r in labels)
        if complete != bool(prior["brier"]):
            raise ValueError(f"{site}/{post}: labeled subset differs from the original run")
        if not complete:
            continue

        item = measured[site, post]
        if [int(r["position"]) for r in labels] != list(range(len(item["menu"]))) or any(
            int(r["comment"]) != candidate["comment"]
            for r, candidate in zip(labels, item["menu"], strict=True)
        ):
            raise ValueError(f"{site}/{post}: labels don't match the original candidates")

        x = item["inputs"]["ridge_bm25"] / frozen["scale"]
        logit = np.asarray(frozen["semantic"])
        probability = expit(x @ logit[:-1] + logit[-1])
        before = x @ frozen["before"]
        detail = np.array([r["label"] == "detail" for r in labels])
        detail_bonus = frozen["mean_gain"]
        after = item["after"]
        detail_only = np.array([float(r["detail_only"]) for r in labels])
        if not np.allclose(after, [float(r["after"]) for r in labels], rtol=0, atol=1e-10):
            raise ValueError(f"{site}/{post}: stored ranks disagree")
        choices = {
            "direct": winners(x @ frozen["direct"]),
            "semantic": winners(before + probability * detail_bonus),
            "known_detail": winners(before + detail * detail_bonus),
            "prioritize_detail": winners(np.where(detail, before, -np.inf) if detail.any() else before),
            "best_observed": winners(after),
        }
        row = {"site": site, "post": post, "group": int(prior["group"]), "has_detail": int(detail.any())}
        for method, mask in choices.items():
            row[method] = float(after[mask].mean())
            row[method + "_detail_only"] = float(detail_only[mask].mean())
            row[method + "_chooses_detail"] = float(detail[mask].mean())
        for method in ("direct", "semantic"):
            for column, saved in ((method, method), (method + "_detail_only", method + "_detail_ndcg"),
                                  (method + "_chooses_detail", method + "_useful")):
                if abs(row[column] - float(prior[saved])) > 1e-10:
                    raise ValueError(f"{site}/{post}: {column} differs from the original run")
        # The hindsight bound uses the best candidate under each evaluation metric.
        row["best_observed_detail_only"] = float(detail_only.max())
        for comparator in ("direct", "semantic"):
            row["known_detail_switches_" + comparator] = int(
                not np.array_equal(choices["known_detail"], choices[comparator])
            )
        rows.append(row)
    return rows


def summarize(rows: list[dict], suffix: str) -> dict:
    return {
        "posts": len(rows),
        "mean": {method: float(np.mean([r[method + suffix] for r in rows])) for method in METHODS},
        "vs_direct": {method: paired(rows, method + suffix, "direct" + suffix) for method in METHODS[1:]},
        "known_detail_vs_semantic": paired(rows, "known_detail" + suffix, "semantic" + suffix),
    }


def run(cache: Path) -> dict[str, str]:
    rows = evaluate(cache)
    summary = {
        "full_reply": summarize(rows, ""),
        "by_site": {site: summarize([r for r in rows if r["site"] == site], "") for site in TEST_ARCHIVES},
        "detail_only": summarize(rows, "_detail_only"),
        "detail_present": summarize([r for r in rows if r["has_detail"]], ""),
        "detail_selected": {
            method: float(np.mean([r[method + "_chooses_detail"] for r in rows])) for method in METHODS
        },
        "known_detail_switches": {
            comparator: sum(r["known_detail_switches_" + comparator] for r in rows)
            for comparator in ("direct", "semantic")
        },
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
        path = RESULTS / name
        if args.verify:
            if path.read_text() != result:
                raise ValueError(f"{path} differs from the stored result")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as file:
                file.write(result)
