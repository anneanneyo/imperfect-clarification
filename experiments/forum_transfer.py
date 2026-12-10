"""Fit on one forum and select questions on another using the same logged replay."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
import csv
import gzip
import json
from pathlib import Path
import sqlite3

import numpy as np

from askubuntu_replies import ROOT, digest, hash_int, train_models
from forum_replies import (
    REVISION, SITES, find_menus, load_cases, make_index, measure_site, read_measurements,
    restore_context,
)
from same_corpus_retrieval import csv_gzip, winners

APPLE = "apple.stackexchange.com"
APPLE_SHA256 = "a016397be6204a736c7c0de459d28c1dbe09f64f8119cb611067a13150cee4e8"
OUTPUT = ROOT / "results/forum_transfer"
REVIEW = ROOT / "results/forum_replies/review.csv"
CONTRASTS = (
    ("bm25_over_ridge", "bm25_after", "ridge_after"),
    ("bm25_over_ridge_without_reply", "bm25_before", "ridge_before"),
    ("additional_reply_effect", "bm25_reply_gain", "ridge_reply_gain"),
    ("training_on_recorded_replies", "bm25_after", "bm25_trained_without_reply"),
)


def prepare_apple(archive: Path, source: Path, destination: Path) -> None:
    if digest(archive) != APPLE_SHA256:
        raise ValueError("Ask Different archive differs from the pinned release")
    destination.mkdir()
    files = {name: source / name for name in ("Posts.xml", "Comments.xml", "PostHistory.xml")}
    with closing(sqlite3.connect(destination / "answers.sqlite")) as db, db:
        questions, branches, dates = make_index(db, files["Posts.xml"])
    menus = find_menus(questions, branches, dates, files["Comments.xml"])
    restored = restore_context(menus, files["PostHistory.xml"])
    marked, other = [], []
    for row in sorted(restored, key=lambda x: hash_int(f"sample/{APPLE}/{x['id']}")):
        group = marked if any(p["kind"] != "other" for p in row["menu"]) else other
        group.append(row)
    selected = marked + other[:max(0, 1800 - len(marked))]
    meta = {
        "site": APPLE, "revision": REVISION, "archive_sha256": APPLE_SHA256,
        "xml_sha256": {name: digest(path) for name, path in files.items()},
        "solutions": len(dates), "threads_before_history_check": len(menus),
        "restored": len(restored), "evaluated": len(selected),
        "recorded_replies": sum(len(row["menu"]) for row in selected),
    }
    (destination / "cases.json").write_text(json.dumps(selected))
    (destination / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


def evaluate(train: list[dict], test: list[dict]) -> tuple[list[dict], dict]:
    fits = train_models(train)
    question_only = train_models([{**row, "after": row["before"]} for row in train])["ridge_bm25"]
    models = {**fits, "bm25_trained_without_reply": question_only}
    rows = []
    for item in test:
        masks = {}
        for name, (weights, scale) in models.items():
            design = "ridge" if name == "ridge" else "ridge_bm25"
            masks[name] = winners((item["inputs"][design] / scale) @ weights)
        before, after = item["before"], item["after"]
        row = {
            "site": item["site"], "post": item["id"], "group": item["group"], "pairs": len(after),
            "query_only": item["query_only"], "uniform": float(after.mean()), "oracle": float(after.max()),
        }
        for method, name in (("ridge", "ridge"), ("ridge_bm25", "bm25")):
            mask = masks[method]
            row[name + "_before"] = float(before[mask].mean())
            row[name + "_after"] = float(after[mask].mean())
            row[name + "_reply_gain"] = row[name + "_after"] - row[name + "_before"]
        row["bm25_trained_without_reply"] = float(after[masks["bm25_trained_without_reply"]].mean())
        rows.append(row)
    return rows, {name: {"weights": w.tolist(), "scale": s.tolist()} for name, (w, s) in models.items()}


def paired(rows: list[dict], left: str, right: str) -> dict:
    delta = np.array([r[left] - r[right] for r in rows])
    groups = defaultdict(list)
    for row, value in zip(rows, delta, strict=True):
        groups[row["group"]].append(value)
    stats = np.array([(sum(values), len(values)) for values in groups.values()])
    rng = np.random.default_rng(20261211)
    boot = np.concatenate([
        stats[rng.integers(len(stats), size=(500, len(stats)))].sum(axis=1)
        for _ in range(20)
    ])
    return {"delta": float(delta.mean()), "ci95": np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]).tolist(),
            "better": int((delta > 1e-12).sum()), "worse": int((delta < -1e-12).sum()),
            "equal": int((abs(delta) <= 1e-12).sum())}


def summarize(rows: list[dict]) -> dict:
    columns = ("query_only", "uniform", "oracle", "ridge_after", "bm25_after",
               "ridge_before", "bm25_before", "bm25_trained_without_reply")
    return {
        "posts": len(rows), "groups": len({r["group"] for r in rows}),
        "ndcg": {name: float(np.mean([r[name] for r in rows])) for name in columns},
        "contrasts": {name: paired(rows, left, right) for name, left, right in CONTRASTS},
    }


def oracle_diagnostic(test: list[dict]) -> dict:
    disjoint = 0
    regret = []
    for row in test:
        before, after = winners(row["before"]), winners(row["after"])
        disjoint += int(not (before & after).any())
        regret.append(float(row["after"].max() - row["after"][before].mean()))
    return {
        "disjoint_winning_questions": disjoint,
        "mean_regret_of_before_reply_oracle": float(np.mean(regret)),
    }


def run(cache: Path) -> dict[str, bytes]:
    cases, meta = load_cases(cache)
    apple = cache / APPLE
    meta[APPLE] = json.loads((apple / "source.json").read_text())
    if meta[APPLE]["revision"] != REVISION or meta[APPLE]["archive_sha256"] != APPLE_SHA256:
        raise ValueError("The Ask Different measurements use a different release")
    cases[APPLE] = json.loads((apple / "cases.json").read_text())
    measured = read_measurements(cache, cases)
    by_site = {site: [r for r in measured if r["site"] == site] for site in cases}
    if any(not branch for branch in by_site.values()):
        raise ValueError("Each split needs cases")
    summary = {"sources": meta, "transfers": {}}
    predictions = []
    for target, sources in ((SITES[0], (SITES[1],)), (SITES[1], (SITES[0],)), (APPLE, SITES)):
        test = by_site[target]
        held_out = {r["group"] for r in test}
        source_rows = [r for site in sources for r in by_site[site]]
        train = [r for r in source_rows if r["group"] not in held_out]
        rows, fits = evaluate(train, test)
        summary["transfers"][target] = {
            "train_sites": list(sources), "training_posts": len(train),
            "removed_title_overlaps": len(source_rows) - len(train), **summarize(rows),
            "oracle_diagnostic": oracle_diagnostic(test), "fits": fits,
        }
        predictions.extend(rows)
    with REVIEW.open(newline="") as stream:
        review = list(csv.DictReader(stream))
    summary["reviewed_replies"] = {}
    for kind in ("unknown", "partial"):
        keys = {(r["site"], int(r["post"])) for r in review if r["label"] == kind}
        subset = [r for r in predictions if (r["site"], r["post"]) in keys]
        summary["reviewed_replies"][kind] = summarize(subset)
    groups = {}
    for row in predictions:
        row["group"] = groups.setdefault(row["group"], len(groups))
    return {
        "summary.json": (json.dumps(summary, indent=2) + "\n").encode(),
        "posts.csv.gz": csv_gzip(predictions),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("archive", type=Path)
    prep.add_argument("source", type=Path)
    prep.add_argument("cache", type=Path)
    measure = sub.add_parser("measure")
    measure.add_argument("cache", type=Path)
    measure.add_argument("--workers", type=int, default=4)
    score = sub.add_parser("score")
    score.add_argument("cache", type=Path)
    score.add_argument("--output", type=Path, default=OUTPUT)
    score.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare_apple(args.archive, args.source, args.cache / APPLE)
    elif args.action == "measure":
        measure_site(args.cache, APPLE, args.workers)
    else:
        if not args.verify and args.output.exists():
            raise FileExistsError(args.output)
        artifacts = run(args.cache)
        if not args.verify:
            args.output.mkdir()
        for name, data in artifacts.items():
            path = args.output / name
            if args.verify:
                saved = path.read_bytes()
                if name.endswith(".gz"):
                    saved, data = gzip.decompress(saved), gzip.decompress(data)
                if data != saved:
                    raise ValueError(f"{name} differs from stored results")
            else:
                path.write_bytes(data)
