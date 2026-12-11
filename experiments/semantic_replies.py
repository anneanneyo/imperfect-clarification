"""Use labels of new facts to estimate the benefit of a clarification reply."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import csv
import gzip
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from askubuntu_replies import ROOT, classify_reply, digest, hash_int, train_models, words
from forum_replies import (
    REVISION, SITES, find_menus, load_cases, make_index, measure_site, read_measurements,
    restore_context,
)
from forum_transfer import APPLE, paired
from preliminary_retrieval import search
from same_corpus_retrieval import csv_gzip, ndcg, winners

TEST_ARCHIVES = {
    "gis.stackexchange.com": "b49fda2e89590a1ea65c2f1b18418a9c2d520db8b9f6dc432c2363535ad027dd",
    "webapps.stackexchange.com": "665287e8516cf90bc4a18a1c27bf4d8b2f87b780ec82acbd7891a45af2f49df8",
}
OUTPUT = ROOT / "results/semantic_replies"
APPLE_SWITCHES = ROOT / "results/reply_effect/apple_switches.csv"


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
        "xml_sha256": {name: digest(file) for name, file in files.items()}, "solutions": len(dates),
        "test_posts": len(cases), "recorded_replies": sum(len(row["menu"]) for row in cases),
    }
    (destination / "cases.json").write_text(json.dumps(cases))
    (destination / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(site, json.dumps(meta), flush=True)


def query_parts(case: dict, pair: dict) -> tuple[list[str], list[str]]:
    query = list(dict.fromkeys([*words(case["query"], 20), *words(pair["question"], 10)]))
    _, cleaned = classify_reply(pair["search_text"])
    return query, [term for term in words(cleaned, 10) if term not in query]


def candidate(site: str, case: dict, position: int, split: str, weight: float = 1.0) -> dict:
    pair = case["menu"][position]
    return {
        "site": site, "post": case["id"], "comment": pair["comment"], "split": split,
        "position": position, "weight": weight, "context": case["query"],
        "question": pair["question"], "reply": pair["reply"],
        "added_words": query_parts(case, pair)[1],
    }


def select_train(cases: dict, measured: list[dict]) -> list[dict]:
    records = []
    for site, menus in cases.items():
        by_post = {r["id"]: r for r in measured if r["site"] == site}
        strata = defaultdict(list)
        for case in menus:
            row = by_post[case["id"]]
            for i, size in enumerate(row["after"] - row["before"]):
                strata[abs(size) > 1e-12].append(candidate(site, case, i, "train"))
        for pool in strata.values():
            subset = sorted(pool, key=lambda x: hash_int(f"semantic-train/{site}/{x['comment']}"))[:32]
            records.extend({**x, "weight": len(pool) / len(subset)} for x in subset)
    return sorted(records, key=lambda r: hash_int(f"blinded-order/{r['site']}/{r['comment']}"))


def select_test(site: str, cases: list[dict]) -> list[dict]:
    menus = sorted(cases, key=lambda r: hash_int(f"semantic-test/{site}/{r['id']}"))[:24]
    return [candidate(site, case, i, "test") for case in menus for i in range(len(case["menu"]))]


def select_apple(cases: list[dict]) -> list[dict]:
    by_id = {r["id"]: r for r in cases}
    out = []
    with APPLE_SWITCHES.open(newline="") as stream:
        for row in csv.DictReader(stream):
            case = by_id[int(row["post"])]
            indices = {pair["comment"]: i for i, pair in enumerate(case["menu"])}
            for role in ("old", "new"):
                item = candidate(APPLE, case, indices[int(row[f"{role}_comment"])], "apple_audit")
                out.append({**item, "role": role})
    return out


def cases_from(cache: Path, site: str) -> list[dict]:
    return json.loads((cache / site / "cases.json").read_text())


def read_labels(path: Path, sample: list[dict]) -> dict:
    with path.open(newline="") as stream:
        contents = list(csv.DictReader(stream))
    indexed = {(r["site"], int(r["post"]), int(r["comment"])): r for r in contents}
    expected = {(r["site"], r["post"], r["comment"]): r for r in sample}
    if indexed.keys() != expected.keys() or len(contents) != len(expected):
        raise ValueError("The labels must cover the fixed sample exactly once")
    for key, label in indexed.items():
        terms = [int(i) - 1 for i in label["detail_words"].split()]
        source = expected[key]
        if label["split"] != source["split"] or label["label"] not in ("detail", "none", "unclear"):
            raise ValueError(f"Invalid label on {key}")
        if len(terms) != len(set(terms)) or any(not 0 <= i < len(source["added_words"]) for i in terms):
            raise ValueError(f"Invalid word positions on {key}")
        if terms and label["label"] != "detail":
            raise ValueError(f"Only a detail reply can have detail-aligned terms: {key}")
        label["positions"] = set(terms)
    return indexed


def trace_labeled(cache: Path, sample: list[dict], labels: dict, measured: dict, cases: dict) -> list[dict]:
    by_site = defaultdict(list)
    for item in sample:
        by_site[item["site"]].append(item)
    traces = []
    for site, items in by_site.items():
        index = (cache / site / "answers.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(index, uri=True)) as db:
            for item in items:
                post, position = item["post"], item["position"]
                case, row = cases[site, post], measured[site, post]
                pair = case["menu"][position]
                label = labels[site, post, item["comment"]]
                query, added = query_parts(case, pair)
                detail = [word for i, word in enumerate(added) if i in label["positions"]]
                other = [word for i, word in enumerate(added) if i not in label["positions"]]
                before, after = float(row["before"][position]), float(row["after"][position])
                goal = {case["solution"]}
                only_detail = ndcg(search(db, query + detail), goal) if detail else before
                only_other = ndcg(search(db, query + other), goal) if other else before
                shift = abs(after - before) > 1e-12
                traces.append({
                    "site": site, "post": post, "comment": item["comment"], "split": item["split"],
                    "label": label["label"], "position": position, "weight": item["weight"],
                    "before": before, "after": after, "detail_only": only_detail, "other_only": only_other,
                    "has_detail_words": int(bool(detail)),
                    "shift_without_detail_words": int(shift and abs(only_detail - before) <= 1e-12
                                                      and abs(only_other - after) <= 1e-12),
                    "shift_with_detail_words_only": int(shift and abs(only_other - before) <= 1e-12
                                                        and abs(only_detail - after) <= 1e-12),
                })
    return traces


def fit_semantic(source: list[dict], traces: list[dict], measured: dict) -> dict:
    direct, scale = train_models(source)["ridge_bm25"]
    before_model = train_models([{**r, "after": r["before"]} for r in source])["ridge_bm25"][0]
    retained = {(r["site"], r["id"]) for r in source}
    labels = [r for r in traces if r["split"] == "train" and r["label"] != "unclear"
              and (r["site"], r["post"]) in retained]
    x = np.array([measured[r["site"], r["post"]]["inputs"]["ridge_bm25"][r["position"]]
                  for r in labels]) / scale
    design = np.column_stack((x, np.ones(len(x))))
    y = np.array([r["label"] == "detail" for r in labels], dtype=float)
    weights = np.array([r["weight"] for r in labels])
    weights /= weights.mean()
    if not y.any() or y.all():
        raise ValueError("Semantic training requires both labels")

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        score = design @ w
        loss = weights @ (np.logaddexp(0.0, score) - y * score) + 5.0 * np.square(w[:-1]).sum()
        gradient = design.T @ (weights * (expit(score) - y))
        gradient[:-1] += 10.0 * w[:-1]
        return float(loss), gradient

    opt = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-12, "maxiter": 300})
    if not opt.success:
        raise RuntimeError(f"Useful-detail classifier did not converge: {opt.message}")
    changes = np.array([r["detail_only"] - r["before"] for r in labels])
    return {
        "direct": direct, "scale": scale, "before": before_model, "semantic": opt.x,
        "mean_gain": float(np.average(changes[y == 1], weights=weights[y == 1])),
        "detail_frequency": float(np.average(y, weights=weights)),
        "training_labels": len(labels), "training_positive": int(y.sum()),
    }


def evaluate(cases: list[dict], model: dict, traces: list[dict]) -> list[dict]:
    by_post = defaultdict(list)
    for t in traces:
        if t["split"] == "test":
            by_post[t["site"], t["post"]].append(t)
    rows = []
    for row in cases:
        x = row["inputs"]["ridge_bm25"] / model["scale"]
        pred = expit(x @ model["semantic"][:-1] + model["semantic"][-1])
        before_prediction = x @ model["before"]
        choices = {"direct": winners(x @ model["direct"]), "before": winners(before_prediction),
                   "semantic": winners(before_prediction + pred * model["mean_gain"])}
        actual = row["after"]
        result = {"site": row["site"], "post": row["id"], "group": row["group"],
                  "pairs": len(actual), "choice_changed": int(not np.array_equal(choices["direct"], choices["semantic"]))}
        result.update({k: float(actual[mask].mean()) for k, mask in choices.items()})
        labels = sorted(by_post.get((row["site"], row["id"]), []), key=lambda x: x["position"])
        if labels and [r["position"] for r in labels] != list(range(len(actual))):
            raise ValueError("The labeled test must cover each sampled menu")
        complete = labels and all(r["label"] != "unclear" for r in labels)
        useful = np.array([r["label"] == "detail" for r in labels], dtype=float)
        detail_values = np.array([r["detail_only"] for r in labels])
        for k, mask in choices.items():
            result[k + "_useful"] = float(useful[mask].mean()) if complete else None
            result[k + "_detail_ndcg"] = float(detail_values[mask].mean()) if complete else None
        result["brier"] = float(np.square(pred - useful).mean()) if complete else None
        result["brier_prior"] = float(np.square(model["detail_frequency"] - useful).mean()) if complete else None
        rows.append(result)
    return rows


def describe(rows: list[dict], columns: tuple[str, ...]) -> dict:
    return {
        "posts": len(rows),
        "averages": {col: float(np.mean([r[col] for r in rows])) for col in columns},
        "semantic_minus_direct": paired(rows, columns[2], columns[0]),
    }


def summarize_traces(traces: list[dict]) -> dict:
    result = {}
    for split in ("train", "test", "apple_audit"):
        counts = defaultdict(Counter)
        for row in traces:
            if row["split"] == split:
                label = row["label"]
                delta = row["after"] - row["before"]
                counts[label]["up" if delta > 1e-12 else "down" if delta < -1e-12 else "same"] += 1
                counts[label]["shift_without_detail_words"] += row["shift_without_detail_words"]
                counts[label]["shift_with_detail_words_only"] += row["shift_with_detail_words_only"]
        result[split] = {label: dict(stats) for label, stats in sorted(counts.items())}
    return result


def run(cache: Path, labels_path: Path) -> dict[str, bytes]:
    cases, meta = load_cases(cache)
    for site, sha in TEST_ARCHIVES.items():
        meta[site] = json.loads((cache / site / "source.json").read_text())
        if meta[site]["archive_sha256"] != sha or meta[site]["revision"] != REVISION:
            raise ValueError(f"{site}: unexpected snapshot")
        cases[site] = cases_from(cache, site)
    cases[APPLE] = cases_from(cache, APPLE)
    measurements = read_measurements(cache, cases)
    primary = [r for r in measurements if r["site"] in TEST_ARCHIVES]
    test_groups = {r["group"] for r in primary}
    candidates = [r for r in measurements if r["site"] in SITES]
    training = [r for r in candidates if r["group"] not in test_groups]
    sample = select_train({site: cases[site] for site in SITES}, candidates)
    sample += [r for site in TEST_ARCHIVES for r in select_test(site, cases[site])]
    sample += select_apple(cases[APPLE])
    labels = read_labels(labels_path, sample)
    measured = {(r["site"], r["id"]): r for r in measurements}
    public = {(site, r["id"]): r for site, menus in cases.items() for r in menus}
    traces = trace_labeled(cache, sample, labels, measured, public)
    model = fit_semantic(training, traces, measured)
    rows = evaluate(primary, model, traces)
    clean = [r for r in rows if r["brier"] is not None]
    methods = ("direct", "before", "semantic")
    cohorts = {}
    for label, predicate in (
        ("has_detail", lambda r: r["label"] == "detail"),
        ("has_shift_without_detail_words", lambda r: r["shift_without_detail_words"]),
    ):
        keys = {(r["site"], r["post"]) for r in traces if r["split"] == "test" and predicate(r)}
        selected = [r for r in clean if (r["site"], r["post"]) in keys]
        cohorts[label] = describe(selected, methods) if selected else {"posts": 0}
    summary = {
        "sources": meta, "training_posts": len(training),
        "removed_title_overlaps": len(candidates) - len(training),
        "test_posts": len(primary), "all": describe(rows, methods),
        "by_site": {s: describe([r for r in rows if r["site"] == s], methods) for s in TEST_ARCHIVES},
        "complete_test_menus": {
            "detail_only_ndcg": describe(clean, tuple(k + "_detail_ndcg" for k in methods)),
            "chooses_detail": describe(clean, tuple(k + "_useful" for k in methods)),
            "brier_gain_over_frequency": paired(clean, "brier_prior", "brier"),
        },
        "annotated_test_cohorts": cohorts,
        "changed_choices": sum(r["choice_changed"] for r in rows),
        "annotation_counts": summarize_traces(traces),
        "model": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in model.items()},
    }
    group_ids = {}
    for row in rows:
        row["group"] = group_ids.setdefault(row["group"], len(group_ids))
    return {
        "summary.json": (json.dumps(summary, indent=2) + "\n").encode(),
        "posts.csv.gz": csv_gzip(rows),
        "labeled_replays.csv.gz": csv_gzip(traces),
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
        for name, data in run(args.cache, args.output / "labels.csv").items():
            path = args.output / name
            if args.verify:
                saved = path.read_bytes()
                if name.endswith(".gz"):
                    saved, data = gzip.decompress(saved), gzip.decompress(data)
                if data != saved:
                    raise ValueError(f"{name} differs from stored results")
            else:
                with path.open("xb") as file:
                    file.write(data)
