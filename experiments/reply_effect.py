"""Predict the signed effect of an unseen clarification reply on retrieval."""
from argparse import ArgumentParser
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from askubuntu_replies import ROOT, digest, train_models
from forum_replies import REVISION, SITES, find_menus, load_cases, make_index, measure_site, read_measurements, restore_context
from forum_transfer import paired
from preliminary_retrieval import center
from qulac_first_question import fit
from same_corpus_retrieval import csv_gzip, winners

TEST_ARCHIVES = {
    "android.stackexchange.com": "ae5db92ed65baf341867271121c575e5ac7066c48a5dd8e85ce2e876681cb3cb",
    "dba.stackexchange.com": "c4e45beb5f954a46b28bda3949e9c7c2a1ff5c6b9c3412422960105a219e6c9d",
}
OUTPUT = ROOT / "results/reply_effect"
EPSILON = 1e-12


def prepare(site: str, archive: Path, source: Path, cache: Path) -> None:
    if digest(archive) != TEST_ARCHIVES[site]:
        raise ValueError(f"{site}: archive differs from the pinned release")
    destination = cache / site
    destination.mkdir()
    files = {name: source / name for name in ("Posts.xml", "Comments.xml", "PostHistory.xml")}
    with closing(sqlite3.connect(destination / "answers.sqlite")) as db, db:
        questions, branches, dates = make_index(db, files["Posts.xml"])
    menus = find_menus(questions, branches, dates, files["Comments.xml"])
    cases = sorted(restore_context(menus, files["PostHistory.xml"]), key=lambda row: row["id"])
    meta = {
        "revision": REVISION, "archive_sha256": TEST_ARCHIVES[site],
        "xml_sha256": {name: digest(file) for name, file in files.items()},
        "solutions": len(dates), "before_history_check": len(menus), "test_posts": len(cases),
        "recorded_replies": sum(len(row["menu"]) for row in cases),
    }
    (destination / "cases.json").write_text(json.dumps(cases))
    (destination / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(site, json.dumps(meta), flush=True)


def change_class(delta: np.ndarray) -> np.ndarray:
    return 1 + (delta > EPSILON).astype(int) - (delta < -EPSILON).astype(int)


def design_with_intercept(x: np.ndarray) -> np.ndarray:
    return np.column_stack((x, np.ones(len(x))))


def logits(x: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    nonzero = x @ coefficients
    return np.column_stack((nonzero[:, 0], np.zeros(len(x)), nonzero[:, 1]))


def logistic(x: np.ndarray, classes: np.ndarray) -> np.ndarray:
    x = design_with_intercept(x)
    target = np.eye(3)[classes]

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        coef = flat.reshape(x.shape[1], 2)
        score = logits(x, coef)
        normalizer = logsumexp(score, axis=1)
        loss = np.sum(normalizer - score[np.arange(len(x)), classes]) + 5.0 * np.square(coef[:-1]).sum()
        residual = (np.exp(score - normalizer[:, None]) - target)[:, [0, 2]]
        gradient = x.T @ residual
        gradient[:-1] += 10.0 * coef[:-1]
        return float(loss), gradient.ravel()

    result = minimize(objective, np.zeros(2 * x.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-7})
    if not result.success:
        raise RuntimeError(f"Change classifier did not converge: {result.message}")
    return result.x.reshape(x.shape[1], 2)


def train(train_rows: list[dict]) -> dict[str, np.ndarray]:
    direct, scale = train_models(train_rows)["ridge_bm25"]
    x = np.concatenate([r["inputs"]["ridge_bm25"] for r in train_rows]) / scale
    before = np.concatenate([center(r["before"]) for r in train_rows])
    d_centered = np.concatenate([center(r["after"] - r["before"]) for r in train_rows])
    before_weights = fit(x, before, correction=True)
    linear_change = fit(x, d_centered, correction=True)
    if not np.allclose(before_weights + linear_change, direct, atol=1e-12, rtol=0):
        raise ValueError("Identical ridge designs must preserve additivity")
    observed = np.concatenate([r["after"] - r["before"] for r in train_rows])
    classes = change_class(observed)
    counts = np.bincount(classes, minlength=3)
    if not np.all(counts):
        raise ValueError("Training must contain all three outcomes")
    averages = np.array([observed[classes == 0].mean(), 0.0, observed[classes == 2].mean()])
    return {
        "scale": scale,
        "direct": direct,
        "before": before_weights,
        "linear_change": linear_change,
        "sign_coefficients": logistic(x, classes),
        "change_by_sign": averages,
        "class_counts": counts,
        "class_frequency": counts / len(observed),
    }


def evaluate(cases: list[dict], model: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for row in cases:
        x = row["inputs"]["ridge_bm25"] / model["scale"]
        after = row["after"]
        probabilities = softmax(logits(design_with_intercept(x), model["sign_coefficients"]), axis=1)
        expected = probabilities @ model["change_by_sign"]
        baseline = x @ model["before"]
        observed = row["after"] - row["before"]
        target = np.eye(3)[change_class(observed)]
        prior = model["class_frequency"]
        direct = winners(x @ model["direct"])
        combined = winners(baseline + expected)
        rows.append({
            "site": row["site"], "post": row["id"], "group": row["group"], "pairs": len(after),
            "direct_ridge_bm25": float(after[direct].mean()),
            "ridge_before_reply": float(after[winners(baseline)].mean()),
            "separate_reply_effect": float(after[combined].mean()),
            "uniform": float(after.mean()), "oracle": float(after.max()),
            "changes_question": int(not np.array_equal(direct, combined)),
            "brier": float(np.square(probabilities - target).sum(axis=1).mean()),
            "brier_frequency": float(np.square(prior - target).sum(axis=1).mean()),
            "change_mse": float(np.square(expected - observed).mean()),
            "change_mse_frequency": float(np.square(prior @ model["change_by_sign"] - observed).mean()),
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    methods = ("direct_ridge_bm25", "ridge_before_reply", "separate_reply_effect", "uniform", "oracle")
    return {
        "posts": len(rows), "groups": len({r["group"] for r in rows}),
        "ndcg": {m: float(np.mean([r[m] for r in rows])) for m in methods},
        "separate_minus_direct": paired(rows, "separate_reply_effect", "direct_ridge_bm25"),
        "separate_minus_before": paired(rows, "separate_reply_effect", "ridge_before_reply"),
        "brier_improvement_over_frequency": paired(rows, "brier_frequency", "brier"),
        "brier": float(np.mean([r["brier"] for r in rows])),
        "brier_frequency": float(np.mean([r["brier_frequency"] for r in rows])),
        "mse_of_change": float(np.mean([r["change_mse"] for r in rows])),
        "mse_of_change_frequency": float(np.mean([r["change_mse_frequency"] for r in rows])),
        "choice_changed": sum(r["changes_question"] for r in rows),
    }


def run(cache: Path) -> dict[str, bytes]:
    cases, meta = load_cases(cache)
    for site, sha in TEST_ARCHIVES.items():
        directory = cache / site
        meta[site] = json.loads((directory / "source.json").read_text())
        if meta[site]["archive_sha256"] != sha or meta[site]["revision"] != REVISION:
            raise ValueError(f"{site}: the index does not use the pinned snapshot")
        cases[site] = json.loads((directory / "cases.json").read_text())
    measurements = read_measurements(cache, cases)
    test = [r for r in measurements if r["site"] in TEST_ARCHIVES]
    groups = {r["group"] for r in test}
    sources = [r for r in measurements if r["site"] in SITES]
    training = [r for r in sources if r["group"] not in groups]
    model = train(training)
    rows = evaluate(test, model)
    summary = {
        "sources": meta, "training_posts": len(training),
        "removed_title_overlaps": len(sources) - len(training),
        "test_sites": list(TEST_ARCHIVES), "all": summarize(rows),
        "by_site": {s: summarize([r for r in rows if r["site"] == s]) for s in TEST_ARCHIVES},
        "model": {name: array.tolist() for name, array in model.items()},
    }
    group_ids = {}
    for row in rows:
        row["group"] = group_ids.setdefault(row["group"], len(group_ids))
    return {
        "summary.json": (json.dumps(summary, indent=2) + "\n").encode(),
        "posts.csv.gz": csv_gzip(rows),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("site", choices=TEST_ARCHIVES)
    prep.add_argument("archive", type=Path)
    prep.add_argument("source", type=Path)
    prep.add_argument("cache", type=Path)
    measure = sub.add_parser("measure")
    measure.add_argument("cache", type=Path)
    measure.add_argument("site", choices=TEST_ARCHIVES)
    measure.add_argument("--workers", type=int, default=4)
    score = sub.add_parser("score")
    score.add_argument("cache", type=Path)
    score.add_argument("--output", type=Path, default=OUTPUT)
    score.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.site, args.archive, args.source, args.cache)
    elif args.action == "measure":
        measure_site(args.cache, args.site, args.workers)
    else:
        if not args.verify and args.output.exists():
            raise FileExistsError(args.output)
        files = run(args.cache)
        if not args.verify:
            args.output.mkdir()
        for name, data in files.items():
            path = args.output / name
            if args.verify:
                saved = path.read_bytes()
                if name.endswith(".gz"):
                    saved, data = gzip.decompress(saved), gzip.decompress(data)
                if saved != data:
                    raise ValueError(f"{name} differs from stored results")
            else:
                path.write_bytes(data)
