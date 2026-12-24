"""Transfer frozen question selectors and decompose their gains by reply availability."""
from argparse import ArgumentParser
from contextlib import closing
import csv
import gzip
import json
from pathlib import Path
import sqlite3
from statistics import fmean

from detail_effect import ARCHIVES as DETAIL_SITES
from document_feature_ablation import (
    ARCHIVES as ABLATION_SITES,
    NONINFERIORITY_MARGIN,
    OUTPUT as ABLATION_OUTPUT,
    measure,
    row_outcomes,
    scores,
    subset_columns,
    subset_key,
)
from forum_replies import REVISION, find_menus, load_cases, make_index, restore_context
from forum_transfer import APPLE, paired
from pre_reply_quality import ARCHIVES as QUALITY_SITES
from pre_reply_quality import PREVIOUS, ROOT, cases_from, csv_gzip, digest, read_site
from reply_effect import TEST_ARCHIVES as REPLY_SITES
from semantic_replies import TEST_ARCHIVES as SEMANTIC_SITES

ARCHIVES = {
    "wordpress.stackexchange.com": "476ebbf5c994d02215692ffac1449c25bad8ecbe5301477ba83aa2132c9de057",
    "gamedev.stackexchange.com": "abc0716a6f48875af9f03bf70fd3f9a093f68faeb4b2598376309b93720f0151",
    "raspberrypi.stackexchange.com": "83eb44b0da6f7fd7229cfe00697391322305a4239ab06ae2ea619e8d656cf6f2",
}
OUTPUT = ROOT / "results/reply_availability_transfer"
METHODS = ("ridge_before", "rank_probability", "ridge_after", "legacy")
OUTCOMES = ("before", "half_available", "after", "reply_change")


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
    metadata = {
        "revision": REVISION,
        "archive_sha256": ARCHIVES[site],
        "xml_sha256": {name: digest(file) for name, file in files.items()},
        "solutions": len(dates),
        "eligible_posts": len(cases),
        "recorded_replies": sum(len(row["menu"]) for row in cases),
    }
    (destination / "cases.json").write_text(json.dumps(cases))
    (destination / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(site, json.dumps(metadata), flush=True)


def known_titles(cache: Path) -> set[str]:
    training, _ = load_cases(cache)
    seen = {case["group"] for cases in training.values() for case in cases}
    for site in (APPLE, *REPLY_SITES, *SEMANTIC_SITES, *DETAIL_SITES, *QUALITY_SITES, *ABLATION_SITES):
        seen.update(case["group"] for case in cases_from(cache, site))
    return seen


def evaluate(row: dict, case: dict, selected: dict, columns: list[int], legacy: dict) -> dict:
    predictions = scores(row, selected, columns)
    predictions["legacy"] = (row["legacy"] / legacy["scale"]) @ legacy["direct"]
    evaluated = row_outcomes(row, predictions)
    result = {
        "site": evaluated["site"],
        "post": evaluated["post"],
        "group": evaluated["group"],
        "recorded_replies": len(case["menu"]),
        "has_uncertainty": int(any(
            item["kind"] in {"uncertainty", "short_unknown"} for item in case["menu"]
        )),
    }
    for method in METHODS:
        before = evaluated[method + "_before"]
        after = evaluated[method + "_after"]
        result.update({
            method + "_before": before,
            method + "_half_available": (before + after) / 2,
            method + "_after": after,
            method + "_reply_change": after - before,
        })
    return result


def summarize(rows: list[dict]) -> dict:
    totals = {"posts": len(rows), "recorded_replies": sum(row["recorded_replies"] for row in rows)}
    if not rows:
        return totals
    quality = {
        outcome: {method: fmean(row[f"{method}_{outcome}"] for row in rows) for method in METHODS}
        for outcome in OUTCOMES
    }
    rank_vs_ridge = {
        outcome: paired(rows, f"rank_probability_{outcome}", f"ridge_before_{outcome}")
        for outcome in OUTCOMES
    }
    controls = {
        baseline: paired(rows, "rank_probability_after", f"{baseline}_after")
        for baseline in ("ridge_after", "legacy")
    }
    return {
        **totals,
        "quality": quality,
        "rank_probability_minus_ridge_before": rank_vs_ridge,
        "rank_probability_after_vs_controls": controls,
    }


def pooled_comparison(new: list[dict], archived_path: Path) -> dict:
    with gzip.open(archived_path, "rt", newline="") as stream:
        prior = []
        for saved in csv.DictReader(stream):
            row = {"group": f"previous/{saved['group']}"}
            for method in ("rank_probability", "ridge_before"):
                before, after = (float(saved[f"{method}_{suffix}"]) for suffix in ("before", "after"))
                row.update({
                    method + "_before": before,
                    method + "_half_available": (before + after) / 2,
                    method + "_after": after,
                    method + "_reply_change": after - before,
                })
            prior.append(row)
    return {
        "previous_posts": len(prior),
        "new_posts": len(new),
        "rank_probability_minus_ridge_before": {
            outcome: paired(prior + new, f"rank_probability_{outcome}", f"ridge_before_{outcome}")
            for outcome in OUTCOMES
        },
    }


def run(cache: Path) -> dict[str, bytes]:
    development = ABLATION_OUTPUT / "development.json"
    prior_posts = ABLATION_OUTPUT / "posts.csv.gz"
    legacy_file = PREVIOUS / "summary.json"
    frozen = json.loads(development.read_text())
    groups = tuple(frozen["selection_groups"])
    selected = frozen["models"][subset_key(groups)]
    columns = subset_columns(groups)
    legacy = json.loads(legacy_file.read_text())["model"]

    seen = known_titles(cache)
    sources, excluded, results = {}, {}, []
    for site, sha in ARCHIVES.items():
        metadata = json.loads((cache / site / "source.json").read_text())
        if metadata["archive_sha256"] != sha or metadata["revision"] != REVISION:
            raise ValueError(f"{site}: unexpected snapshot")
        sources[site] = metadata
        cases = cases_from(cache, site)
        measurements = read_site(cache, site, cases)
        rows = [
            evaluate(row, case, selected, columns, legacy)
            for case, row in zip(cases, measurements, strict=True)
            if case["group"] not in seen
        ]
        excluded[site] = len(cases) - len(rows)
        results.extend(rows)

    summary = {
        "source_models": {
            str(development.relative_to(ROOT)): digest(development),
            str(legacy_file.relative_to(ROOT)): digest(legacy_file),
        },
        "feature_groups": groups,
        "noninferiority_margin": NONINFERIORITY_MARGIN,
        "sources": sources,
        "excluded_titles": excluded,
        "all": summarize(results),
        "by_site": {s: summarize([r for r in results if r["site"] == s]) for s in ARCHIVES},
        "uncertainty_screen": summarize([r for r in results if r["has_uncertainty"]]),
        "previous_and_current_test": pooled_comparison(results, prior_posts),
    }
    groups_by_title = {}
    for row in results:
        row["group"] = groups_by_title.setdefault(row["group"], len(groups_by_title))
    return {"summary.json": (json.dumps(summary, indent=2) + "\n").encode(),
            "posts.csv.gz": csv_gzip(results)}


def main() -> None:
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
    score = actions.add_parser("score")
    score.add_argument("cache", type=Path)
    score.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.site, args.archive, args.xml, args.cache)
    elif args.action == "measure":
        measure(args.cache, args.site, args.workers)
    else:
        for name, result in run(args.cache).items():
            path = OUTPUT / name
            if args.verify:
                saved = path.read_bytes()
                if name.endswith(".gz"):
                    saved, result = gzip.decompress(saved), gzip.decompress(result)
                if result != saved:
                    raise ValueError(f"{path} differs from stored results")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as file:
                    file.write(result)


if __name__ == "__main__":
    main()
