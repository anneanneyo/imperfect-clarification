"""Ablate document features and compare two estimators on new forum sites."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sqlite3

import numpy as np

from detail_effect import ARCHIVES as EFFECT_SITES
from forum_replies import REVISION, find_menus, load_cases, make_index, read_measurements, restore_context
from forum_transfer import APPLE, paired
from pre_reply_quality import (
    ARCHIVES as DEV_SITES, DOCUMENT_FEATURES, OUTPUT as PRE_REPLY, PREVIOUS, ROOT,
    cases_from, center, csv_gzip, digest, expected_ndcg, fit_rank_model, fit_rich_ridge,
    measure_batch, read_site, winners,
)
from reply_effect import TEST_ARCHIVES as REPLY_EFFECT_SITES
from semantic_replies import TEST_ARCHIVES as SEMANTIC_SITES

ARCHIVES = {
    "electronics.stackexchange.com": "f74c676ff042a3f14af428acc02ae5e8877c8a9c50a34d5614537618abb29bb4",
    "diy.stackexchange.com": "1dcb82bfe01feee556dd0fdf2020e35633c19565791ee77820732546bbe47205",
}
GROUPS = {
    "bm25_rank": ("relative_bm25", "bm25_share", "rank_discount"),
    "original_results": ("base_reciprocal_rank", "base_relative_bm25"),
    "document_content": ("post_coverage", "query_coverage", "answer_overlap", "number_coverage",
                         "top_word_coverage", "answer_unique_length"),
    "new_question_words": ("new_question_coverage",),
}
OUTPUT = ROOT / "results/document_feature_ablation"
SELECT_TOLERANCE = 0.001
NONINFERIORITY_MARGIN = 0.005
METHODS = ("ridge_before", "rank_probability", "ridge_after")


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


def measure(cache: Path, site: str, workers: int) -> None:
    directory = cache / site
    cases = cases_from(cache, site)
    tasks = [(directory / "answers.sqlite", True, cases[i:i + 32])
             for i in range(0, len(cases), 32)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(measure_batch, tasks):
            rows.extend(batch)
            print(f"{site}: {len(rows)}/{len(cases)}", flush=True)
    temporary = directory / "pre_reply_quality.json.gz.tmp"
    with gzip.open(temporary, "wt") as stream:
        json.dump({"case_sha256": digest(directory / "cases.json"), "rows": rows}, stream)
    temporary.replace(directory / "pre_reply_quality.json.gz")


def subset_key(groups: tuple[str, ...]) -> str:
    return "+".join(groups) or "mask_only"


def subset_columns(groups: tuple[str, ...]) -> list[int]:
    members = {name for group in groups for name in GROUPS[group]}
    return [i for i, name in enumerate(DOCUMENT_FEATURES) if name in members]


def restrict(row: dict, columns: list[int]) -> dict:
    doc = row["doc"][:, :, columns]
    same = np.concatenate((doc, row["retrieved"][:, :, None]), axis=2)
    return {**row, "doc": doc, "rich": center(same.reshape(len(same), -1))}


def fit_subset(training: list[dict], columns: list[int]) -> dict:
    sample = [restrict(r, columns) for r in training]
    return {"rank": fit_rank_model(sample), "ridge": fit_rich_ridge(sample)}


def scores(row: dict, model: dict, columns: list[int]) -> dict:
    sample = restrict(row, columns)
    ridge = model["ridge"]
    x = sample["rich"] / ridge["scale"]
    return {
        "ridge_before": x @ ridge["before"], "rank_probability": expected_ndcg(sample, model["rank"]),
        "ridge_after": x @ ridge["after"],
    }


def row_outcomes(row: dict, predictions: dict) -> dict:
    result = {"site": row["site"], "post": row["id"], "group": row["group"]}
    target = center(row["before"])
    for method, estimate in predictions.items():
        mask = winners(estimate)
        for outcome in ("before", "after"):
            result[method + "_" + outcome] = float(row[outcome][mask].mean())
        result[method + "_mse"] = float(np.square(center(estimate) - target).mean())
    return result


def means(rows: list[dict], methods: tuple[str, ...] = METHODS) -> dict:
    return {outcome: {m: float(np.mean([r[m + "_" + outcome] for r in rows])) for m in methods}
            for outcome in ("before", "after", "mse")}


def train_rows(cache: Path) -> list[dict]:
    training_cases, _ = load_cases(cache)
    training = [r for s, cases in training_cases.items() for r in read_site(cache, s, cases)]
    previous_train = read_measurements(cache, training_cases)
    for row, prior in zip(training, previous_train, strict=True):
        if ((row["site"], row["id"]) != (prior["site"], prior["id"]) or
                not np.array_equal(row["before"], prior["before"]) or
                not np.allclose(row["legacy"], prior["inputs"]["ridge_bm25"], rtol=0, atol=1e-12)):
            raise ValueError("Training data differs from the original run")
        row["after"] = prior["after"]
    return training


def attribution(values: dict) -> dict:
    n = len(GROUPS)
    full = tuple(GROUPS)
    result = {}
    for group in GROUPS:
        without = tuple(g for g in GROUPS if g != group)
        result[group] = {}
        for method in METHODS[:2]:
            result[group][method] = {}
            for outcome in ("before", "after"):
                average = 0.0
                for size in range(n):
                    for subset in combinations(without, size):
                        added = tuple(g for g in GROUPS if g == group or g in subset)
                        change = (values[added][outcome][method] - values[subset][outcome][method])
                        average += change / (n * comb(n - 1, size))
                result[group][method][outcome] = {
                    "average_marginal_gain": average,
                    "full_minus_without": values[full][outcome][method] - values[without][outcome][method],
                    "alone_minus_mask": values[(group,)][outcome][method] - values[()][outcome][method],
                }
    return result


def individual_removals(training: list[dict], dev: list[dict], full: dict) -> dict:
    result = {}
    for i, feature in enumerate(DOCUMENT_FEATURES):
        keep = [j for j in range(len(DOCUMENT_FEATURES)) if j != i]
        model = fit_subset(training, keep)
        without = means([row_outcomes(r, scores(r, model, keep)) for r in dev])
        result[feature] = {outcome: {m: full[outcome][m] - without[outcome][m] for m in METHODS[:2]}
                           for outcome in ("before", "after")}
    return result


def development(cache: Path) -> dict:
    columns = [name for names in GROUPS.values() for name in names]
    if sorted(columns) != sorted(DOCUMENT_FEATURES):
        raise ValueError("The feature groups must partition the raw inputs")
    training = train_rows(cache)
    known = {r["group"] for r in training}
    dev = [r for site in DEV_SITES for r in read_site(cache, site, cases_from(cache, site))
           if r["group"] not in known]
    full = tuple(GROUPS)
    subsets = [group for size in range(len(GROUPS) + 1) for group in combinations(GROUPS, size)]
    fitted, performance = {}, {}
    for groups in subsets:
        keep = subset_columns(groups)
        model = fit_subset(training, keep)
        fitted[groups] = model
        performance[groups] = means([row_outcomes(r, scores(r, model, keep)) for r in dev])
    selection = {
        groups: float(np.mean([p["before"][m] for m in METHODS[:2]]))
        for groups, p in performance.items()
    }
    threshold = max(selection.values()) - SELECT_TOLERANCE
    chosen = min((g for g in subsets if selection[g] >= threshold), key=lambda g: (len(g), -selection[g]))
    checked = dict.fromkeys([chosen, full, *(tuple(g for g in GROUPS if g != drop) for drop in GROUPS)])

    original = json.loads((PRE_REPLY / "summary.json").read_text())
    if not np.allclose(fitted[full]["rank"]["weights"], original["model"]["rank"]["weights"],
                       atol=1e-12, rtol=0):
        raise ValueError("The full probability model differs from its frozen fit")
    return {
        "groups": GROUPS, "training_posts": len(training), "development_posts": len(dev),
        "selection_tolerance": SELECT_TOLERANCE, "selection_groups": chosen,
        "development": {subset_key(g): {"selection_score": selection[g], **p} for g, p in performance.items()},
        "attribution": attribution(performance),
        "individual_full_minus_without": individual_removals(training, dev, performance[full]),
        "models": {subset_key(g): {"groups": g, **fitted[g]} for g in checked},
    }


def contrasts(rows: list[dict]) -> dict:
    pairs = (
        ("rank_probability", "ridge_before", "after"), ("rank_probability", "ridge_before", "before"),
        ("rank_probability", "ridge_before", "mse"),
        ("rank_probability", "ridge_after", "after"), ("ridge_before", "ridge_after", "after"),
        ("rank_probability", "legacy", "after"), ("ridge_before", "legacy", "after"),
    )
    return {f"{left}_vs_{right}_{outcome}": paired(rows, f"{left}_{outcome}", f"{right}_{outcome}")
            for left, right, outcome in pairs}


def summarize(rows: list[dict]) -> dict:
    return {"posts": len(rows), "quality": means(rows, (*METHODS, "legacy")), "contrasts": contrasts(rows)}


def fresh_test(cache: Path, frozen: dict) -> dict[str, bytes]:
    trained, _ = load_cases(cache)
    known = {r["group"] for cases in trained.values() for r in cases}
    for site in (APPLE, *REPLY_EFFECT_SITES, *SEMANTIC_SITES, *EFFECT_SITES, *DEV_SITES):
        known.update(r["group"] for r in cases_from(cache, site))
    data, sources, overlaps = [], {}, {}
    for site, sha in ARCHIVES.items():
        meta = json.loads((cache / site / "source.json").read_text())
        if meta["archive_sha256"] != sha or meta["revision"] != REVISION:
            raise ValueError(f"{site}: unexpected snapshot")
        sources[site] = meta
        archived = read_site(cache, site, cases_from(cache, site))
        eligible = [r for r in archived if r["group"] not in known]
        overlaps[site] = len(archived) - len(eligible)
        data.extend(eligible)
    legacy = json.loads((PREVIOUS / "summary.json").read_text())["model"]
    checked = {}
    for name, model in frozen["models"].items():
        cols = subset_columns(tuple(model["groups"]))
        checked[name] = [
            row_outcomes(r, {**scores(r, model, cols), "legacy": (r["legacy"] / legacy["scale"]) @ legacy["direct"]})
            for r in data
        ]
    selection = tuple(frozen["selection_groups"])
    selected = checked[subset_key(selection)]
    full = checked[subset_key(tuple(GROUPS))]
    drop_group = {}
    for group in GROUPS:
        other = checked[subset_key(tuple(g for g in GROUPS if g != group))]
        differences = []
        for first, second in zip(full, other, strict=True):
            differences.append({**first, **{m + "_without_" + outcome: second[m + "_" + outcome]
                                            for m in METHODS[:2] for outcome in ("before", "after")}})
        drop_group[group] = {
            outcome: {m: paired(differences, m + "_" + outcome, m + "_without_" + outcome) for m in METHODS[:2]}
            for outcome in ("before", "after")
        }
    summary = {
        "sources": sources, "excluded_titles": overlaps, "posts": len(data),
        "replies": sum(len(r["before"]) for r in data), "selection_groups": selection,
        "noninferiority_margin": NONINFERIORITY_MARGIN,
        "selected": summarize(selected),
        "by_site": {s: summarize([r for r in selected if r["site"] == s]) for s in ARCHIVES},
        "full": summarize(full), "full_minus_without_group": drop_group,
    }
    ids = {}
    for row in selected:
        row["group"] = ids.setdefault(row["group"], len(ids))
    return {"summary.json": (json.dumps(summary, indent=2) + "\n").encode(),
            "posts.csv.gz": csv_gzip(selected)}


def save_or_verify(name: str, fresh: bytes, verify: bool) -> None:
    path = OUTPUT / name
    if verify:
        saved = path.read_bytes()
        if name.endswith(".gz"):
            saved, fresh = gzip.decompress(saved), gzip.decompress(fresh)
        if saved != fresh:
            raise ValueError(f"{path} differs from stored results")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(fresh)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("prepare")
    prep.add_argument("site", choices=ARCHIVES)
    prep.add_argument("archive", type=Path)
    prep.add_argument("xml", type=Path)
    prep.add_argument("cache", type=Path)
    extract = actions.add_parser("measure")
    extract.add_argument("cache", type=Path)
    extract.add_argument("site", choices=ARCHIVES)
    extract.add_argument("--workers", type=int, default=3)
    for name in ("development", "score"):
        sub = actions.add_parser(name)
        sub.add_argument("cache", type=Path)
        sub.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.site, args.archive, args.xml, args.cache)
    elif args.action == "measure":
        measure(args.cache, args.site, args.workers)
    elif args.action == "development":
        saved = development(args.cache)
        save_or_verify("development.json", (json.dumps(saved, separators=(",", ":")) + "\n").encode(),
                       args.verify)
    else:
        saved = json.loads((OUTPUT / "development.json").read_text())
        for name, data in fresh_test(args.cache, saved).items():
            save_or_verify(name, data, args.verify)
