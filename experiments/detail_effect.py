"""Predict the signed retrieval effect of a useful reply detail from pre-reply features."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
import csv
import gzip
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.special import expit

from askubuntu_replies import ROOT, digest, hash_int
from forum_replies import (
    REVISION, find_menus, load_cases, make_index, measure_site, read_measurements,
    restore_context,
)
from forum_transfer import APPLE, paired
from reply_effect import TEST_ARCHIVES as REPLY_EFFECT_SITES
from same_corpus_retrieval import csv_gzip, winners
from semantic_replies import (
    OUTPUT as PREVIOUS, TEST_ARCHIVES as SEMANTIC_SITES, candidate, cases_from, trace_labeled,
)

ARCHIVES = {
    "serverfault.com": "342b17070f371406735b029b3dc3a948d6d59cf51858bb27f04a0df194a239ac",
    "stats.stackexchange.com": "29a07c572c013166c03285ccc788c0e42f128b8317ea8365228506cc8df4bf85",
}
OUTPUT = ROOT / "results/detail_effect"
METHODS = ("direct", "before", "average_effect", "learned_effect", "best_observed")


def prepare(site: str, archive: Path, source: Path, cache: Path) -> None:
    if digest(archive) != ARCHIVES[site]:
        raise ValueError(f"{site}: wrong archive")
    destination = cache / site
    files = {name: source / name for name in ("Posts.xml", "Comments.xml", "PostHistory.xml")}
    destination.mkdir()
    with closing(sqlite3.connect(destination / "answers.sqlite")) as db, db:
        questions, branches, dates = make_index(db, files["Posts.xml"])
    menus = find_menus(questions, branches, dates, files["Comments.xml"])
    cases = sorted(restore_context(menus, files["PostHistory.xml"]), key=lambda row: row["id"])
    meta = {
        "revision": REVISION, "archive_sha256": ARCHIVES[site],
        "xml_sha256": {name: digest(file) for name, file in files.items()}, "solutions": len(dates),
        "eligible_posts": len(cases), "recorded_replies": sum(len(row["menu"]) for row in cases),
    }
    (destination / "cases.json").write_text(json.dumps(cases))
    (destination / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(site, json.dumps(meta), flush=True)


def train_sample(cases: dict, measured: list[dict]) -> list[dict]:
    by_post = {(r["site"], r["id"]): r for r in measured}
    strata = defaultdict(list)
    for site, menus in cases.items():
        for case in menus:
            row = by_post[site, case["id"]]
            for position, change in enumerate(row["after"] - row["before"]):
                strata[site, abs(change) > 1e-12].append(candidate(site, case, position, "train"))
    sample = []
    for (site, _), pool in strata.items():
        subset = sorted(pool, key=lambda x: hash_int(f"semantic-train/{site}/{x['comment']}"))[:48]
        sample.extend({**x, "weight": len(pool) / len(subset)} for x in subset)
    return sample


def test_cases(cache: Path, training: dict) -> tuple[dict, dict, dict]:
    used = {c["group"] for cases in training.values() for c in cases}
    for site in (APPLE, *REPLY_EFFECT_SITES, *SEMANTIC_SITES):
        used.update(c["group"] for c in cases_from(cache, site))
    all_new, retained, metadata = {}, {}, {}
    for site, sha in ARCHIVES.items():
        metadata[site] = json.loads((cache / site / "source.json").read_text())
        if metadata[site]["archive_sha256"] != sha or metadata[site]["revision"] != REVISION:
            raise ValueError(f"{site}: unexpected snapshot")
        all_new[site] = cases_from(cache, site)
        retained[site] = [c for c in all_new[site] if c["group"] not in used]
    return all_new, retained, metadata


def test_sample(cases: dict) -> list[dict]:
    sample = []
    for site, menus in cases.items():
        picked = sorted(menus, key=lambda c: hash_int(f"detail-effect-test/{site}/{c['id']}"))[:24]
        sample.extend(candidate(site, case, i, "test") for case in picked for i in range(len(case["menu"])))
    return sample


def key(row: dict) -> tuple:
    return row["site"], int(row["post"]), int(row["comment"])


def old_labels() -> dict:
    with (PREVIOUS / "labels.csv").open(newline="") as stream:
        return {key(row): row for row in csv.DictReader(stream) if row["split"] == "train"}


def ordered(sample: list[dict]) -> list[dict]:
    return sorted(sample, key=lambda r: hash_int(f"detail-effect-review/{r['site']}/{r['comment']}"))


def review(cache: Path, split: str) -> list[dict]:
    training, _ = load_cases(cache)
    if split == "train":
        old = old_labels()
        return ordered([r for r in train_sample(training, read_measurements(cache, training)) if key(r) not in old])
    _, cases, _ = test_cases(cache, training)
    return ordered(test_sample(cases))


def load_labels(sample: list[dict], path: Path) -> dict:
    labels = old_labels()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if key(row) in labels:
                raise ValueError(f"Duplicate label: {key(row)}")
            labels[key(row)] = row
    expected = {key(r): r for r in sample}
    if expected.keys() != labels.keys():
        raise ValueError("Labels don't match the fixed training and test samples")
    for k, item in expected.items():
        label = labels[k]
        terms = [int(i) - 1 for i in label["detail_words"].split()]
        if label["split"] != item["split"] or label["label"] not in ("detail", "none", "unclear"):
            raise ValueError(f"Invalid label on {k}")
        if len(terms) != len(set(terms)) or any(not 0 <= i < len(item["added_words"]) for i in terms):
            raise ValueError(f"Invalid word positions on {k}")
        if terms and label["label"] != "detail":
            raise ValueError(f"Only a detail reply can have detail-aligned terms: {k}")
        label["positions"] = set(terms)
    return labels


def fit_effect(traces: list[dict], measured: dict, frozen: dict) -> dict:
    details = [r for r in traces if r["label"] == "detail"]
    x = np.array([measured[r["site"], r["post"]]["inputs"]["ridge_bm25"][r["position"]]
                  for r in details]) / frozen["scale"]
    observed = np.array([r["detail_only"] - r["before"] for r in details])
    weights = np.array([r["weight"] for r in details])
    weights /= weights.mean()
    mean_x = np.average(x, axis=0, weights=weights)
    mean_gain = float(np.average(observed, weights=weights))
    centered = x - mean_x
    weighted = centered.T * weights
    beta = np.linalg.solve(weighted @ centered + 30 * np.eye(x.shape[1]),
                           weighted @ (observed - mean_gain))
    return {
        "mean_gain": mean_gain, "weights": beta.tolist(), "intercept": float(mean_gain - mean_x @ beta),
        "detail_labels": len(details), "up": int((observed > 1e-12).sum()),
        "down": int((observed < -1e-12).sum()), "unchanged": int((abs(observed) <= 1e-12).sum()),
    }


def predictions(item: dict, frozen: dict, effect: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    x = item["inputs"]["ridge_bm25"] / frozen["scale"]
    logit = np.asarray(frozen["semantic"])
    probability = expit(x @ logit[:-1] + logit[-1])
    base = x @ frozen["before"]
    gain = x @ effect["weights"] + effect["intercept"]
    scores = {
        "direct": x @ frozen["direct"], "before": base,
        "average_effect": base + probability * effect["mean_gain"],
        "learned_effect": base + probability * gain,
    }
    return {name: winners(score) for name, score in scores.items()}, probability, gain


def evaluate(cases: list[dict], frozen: dict, effect: dict, traces: list[dict]) -> list[dict]:
    labeled = defaultdict(list)
    for r in traces:
        labeled[r["site"], r["post"]].append(r)
    rows = []
    for item in cases:
        choices, probability, gain = predictions(item, frozen, effect)
        site, post = item["site"], item["id"]
        after = item["after"]
        row = {"site": site, "post": post, "group": item["group"], "pairs": len(after)}
        row.update({name: float(after[mask].mean()) for name, mask in choices.items()})
        row["best_observed"] = float(after.max())
        for comparator in ("direct", "average_effect", "before"):
            row["switches_" + comparator] = int(not np.array_equal(choices["learned_effect"], choices[comparator]))

        labels = sorted(labeled[site, post], key=lambda r: r["position"])
        if labels and [r["position"] for r in labels] != list(range(len(after))):
            raise ValueError(f"{site}/{post}: test labels don't cover all positions")
        known = np.array([r["position"] for r in labels if r["label"] != "unclear"], dtype=int)
        detail = np.array([r["position"] for r in labels if r["label"] == "detail"], dtype=int)
        detail_only = np.array([r["detail_only"] for r in labels])
        target = detail_only - item["before"] if labels else np.array([])
        for name, mask in choices.items():
            row[name + "_detail_only"] = float(detail_only[mask].mean()) if len(known) == len(after) else None
        row["best_observed_detail_only"] = float(detail_only.max()) if len(known) == len(after) else None
        row["labeled_detail"] = len(detail)
        row["labeled_known"] = len(known)
        for name, indices, multiplier in (
            ("conditional", detail, np.ones(len(after))), ("expected", known, probability),
        ):
            for method, estimate in (("average_effect", effect["mean_gain"]), ("learned_effect", gain)):
                squared = np.square((multiplier * estimate)[indices] - target[indices])
                row[f"{method}_{name}_mse"] = float(squared.mean()) if len(squared) else None
        rows.append(row)
    return rows


def summarize(rows: list[dict], suffix: str = "") -> dict:
    scored = [r for r in rows if r["direct" + suffix] is not None]
    return {
        "posts": len(scored),
        "means": {name: float(np.mean([r[name + suffix] for r in scored])) for name in METHODS},
        "learned_vs_direct": paired(scored, "learned_effect" + suffix, "direct" + suffix),
        "learned_vs_average": paired(scored, "learned_effect" + suffix, "average_effect" + suffix),
        "learned_vs_before": paired(scored, "learned_effect" + suffix, "before" + suffix),
    }


def forecast_summary(rows: list[dict], name: str) -> dict:
    learned, average = f"learned_effect_{name}_mse", f"average_effect_{name}_mse"
    subset = [r for r in rows if r[learned] is not None]
    return {
        "posts": len(subset), "replies": sum(r["labeled_detail" if name == "conditional" else "labeled_known"]
                                           for r in subset),
        "mse": {key: float(np.mean([r[key] for r in subset])) for key in (learned, average)},
        "learned_minus_average": paired(subset, learned, average),
    }


def run(cache: Path, labels_path: Path) -> dict[str, bytes]:
    frozen = json.loads((PREVIOUS / "summary.json").read_text())["model"]
    training, _ = load_cases(cache)
    all_new, retained, metadata = test_cases(cache, training)
    train_measured = read_measurements(cache, training)
    train_selection = train_sample(training, train_measured)
    test_selection = test_sample(retained)
    labels = load_labels(train_selection + test_selection, labels_path)
    train_cases = {(site, c["id"]): c for site, menus in training.items() for c in menus}
    train_by_post = {(r["site"], r["id"]): r for r in train_measured}
    train_traces = trace_labeled(cache, train_selection, labels, train_by_post, train_cases)
    model = fit_effect(train_traces, train_by_post, frozen)

    kept = {(site, c["id"]): c for site, menus in retained.items() for c in menus}
    measured = {(r["site"], r["id"]): r for r in read_measurements(cache, all_new)
                if (r["site"], r["id"]) in kept}
    test_traces = trace_labeled(cache, test_selection, labels, measured, kept)
    rows = evaluate(list(measured.values()), frozen, model, test_traces)
    summary = {
        "sources": metadata, "training_posts": len(train_measured), "training_labeled": len(train_traces),
        "test_labeled": len(test_traces), "model": model,
        "excluded_titles": {s: len(all_new[s]) - len(retained[s]) for s in ARCHIVES},
        "full_reply": summarize(rows),
        "by_site": {s: summarize([r for r in rows if r["site"] == s]) for s in ARCHIVES},
        "detail_only": summarize(rows, "_detail_only"),
        "effect_error": {name: forecast_summary(rows, name) for name in ("conditional", "expected")},
        "switches": {name: sum(r["switches_" + name] for r in rows)
                     for name in ("direct", "average_effect", "before")},
    }
    groups = {}
    for row in rows:
        row["group"] = groups.setdefault(row["group"], len(groups))
    return {
        "summary.json": (json.dumps(summary, indent=2) + "\n").encode(),
        "posts.csv.gz": csv_gzip(rows),
        "labeled_replays.csv.gz": csv_gzip(train_traces + test_traces),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("prepare")
    prep.add_argument("site", choices=ARCHIVES)
    prep.add_argument("archive", type=Path)
    prep.add_argument("xml", type=Path)
    prep.add_argument("cache", type=Path)
    measure = actions.add_parser("measure")
    measure.add_argument("cache", type=Path)
    measure.add_argument("site", choices=ARCHIVES)
    measure.add_argument("--workers", type=int, default=4)
    sample_cli = actions.add_parser("review")
    sample_cli.add_argument("cache", type=Path)
    sample_cli.add_argument("split", choices=("train", "test"))
    score = actions.add_parser("score")
    score.add_argument("cache", type=Path)
    score.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.site, args.archive, args.xml, args.cache)
    elif args.action == "measure":
        measure_site(args.cache, args.site, args.workers)
    elif args.action == "review":
        print(json.dumps(review(args.cache, args.split), ensure_ascii=False))
    else:
        for name, data in run(args.cache, OUTPUT / "labels.csv").items():
            path = OUTPUT / name
            if args.verify:
                saved = path.read_bytes()
                if name.endswith(".gz"):
                    saved, data = gzip.decompress(saved), gzip.decompress(data)
                if data != saved:
                    raise ValueError(f"{name} differs from stored results")
            else:
                with path.open("xb") as file:
                    file.write(data)
