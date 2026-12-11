"""Use the contents of preliminary BM25 results to predict retrieval quality."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from askubuntu_replies import ROOT, classify_reply, digest, features, train_models, words
from detail_effect import ARCHIVES as EFFECT_SITES, OUTPUT as EFFECT_OUTPUT, PREVIOUS
from forum_replies import REVISION, SITES, find_menus, load_cases, make_index, read_measurements, restore_context
from forum_transfer import APPLE, paired
from preliminary_retrieval import TOP_K, center, retrieval_features, search
from qulac_first_question import fit
from reply_effect import TEST_ARCHIVES as REPLY_EFFECT_SITES
from same_corpus_retrieval import DISCOUNTS, csv_gzip, ndcg, winners
from semantic_replies import TEST_ARCHIVES as SEMANTIC_SITES, cases_from

ARCHIVES = {
    "blender.stackexchange.com": "faf95fbc1620a3c8e479ade6c248272fc280c65e04dd319f2b9c78959d9cb2cf",
    "tex.stackexchange.com": "9fafcafaf93618b86c5a50bb149f4ff81c202c658f56e3708bfd36cf79625055",
}
OUTPUT = ROOT / "results/pre_reply_quality"
DOCUMENT_FEATURES = (
    "relative_bm25", "bm25_share", "base_reciprocal_rank", "base_relative_bm25", "rank_discount",
    "post_coverage", "query_coverage", "new_question_coverage", "answer_overlap",
    "number_coverage", "top_word_coverage", "answer_unique_length",
)
METHODS = (
    "direct", "before", "rich_direct", "rich_before", "rank_probability", "rank_plus_detail",
)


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


def document_features(db, ranked, base_ranks, post_words, expanded, new_words, word_cache) -> list:
    missing = [doc for doc, _ in ranked if doc not in word_cache]
    if missing:
        marks = ",".join("?" for _ in missing)
        word_cache.update({doc: set(words(text, 400)) for doc, text in db.execute(
            f"SELECT rowid, lead FROM pages WHERE rowid IN ({marks})", missing
        )})
    score_max = ranked[0][1] if ranked else 1.0
    score_sum = sum(score for _, score in ranked)
    numbers = {term for term in expanded if term.isdecimal()}
    head = set(expanded[:5])
    joint = set(expanded)
    result = []
    for i, (doc, score) in enumerate(ranked):
        body = word_cache[doc]
        base_rank, base_score = base_ranks.get(doc, (0.0, 0.0))
        shared = len(body & joint)
        result.append([
            score / max(score_max, 1e-12), score / max(score_sum, 1e-12),
            base_rank, base_score, float(DISCOUNTS[i]),
            len(body & post_words) / max(len(post_words), 1), shared / max(len(joint), 1),
            len(body & new_words) / max(len(new_words), 1), shared / max(len(body), 1),
            len(body & numbers) / max(len(numbers), 1),
            len(body & head) / max(len(head), 1), float(np.log1p(len(body))),
        ])
    return result


def measure_case(db, case: dict, replay_reply: bool) -> dict:
    post, goal = case["query"], {case["solution"]}
    post_words = words(post, 120)
    query = tuple(post_words[:20])
    baseline = search(db, list(query))
    base_top = baseline[0][1] if baseline else 1.0
    base_ranks = {doc: (1 / rank, score / max(base_top, 1e-12))
                  for rank, (doc, score) in enumerate(baseline, 1)}
    retrieval, text, doc_features, accepted_rank, before, after = [], [], [], [], [], []
    rankings, word_cache = {query: baseline}, {}
    for pair in case["menu"]:
        question = pair["question"]
        added = words(question, 10)
        joint = tuple(dict.fromkeys((*query, *added)))
        if joint not in rankings:
            rankings[joint] = search(db, list(joint))
        ranked = rankings[joint]
        text.append(features(post, question)[1:])
        retrieval.append(retrieval_features(baseline, ranked))
        doc_features.append(document_features(db, ranked, base_ranks, set(post_words), joint,
                                              set(added) - set(query), word_cache))
        accepted_rank.append(next((i for i, (doc, _) in enumerate(ranked) if doc in goal), TOP_K))
        before.append(ndcg(ranked, goal))
        if replay_reply:
            _, cleaned = classify_reply(pair["search_text"])
            with_reply = tuple(dict.fromkeys((*joint, *words(cleaned, 10))))
            if with_reply not in rankings:
                rankings[with_reply] = search(db, list(with_reply))
            after.append(ndcg(rankings[with_reply], goal))
    return {
        "id": case["id"], "before": before, "after": after,
        "inputs": np.column_stack((center(np.array(text)), center(np.array(retrieval)))).tolist(),
        "documents": doc_features, "accepted_rank": accepted_rank,
    }


def measure_batch(task: tuple) -> list[dict]:
    index, replay, cases = task
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return [measure_case(db, case, replay) for case in cases]


def measure_site(cache: Path, site: str, workers: int) -> None:
    directory = cache / site
    cases = cases_from(cache, site)
    tasks = [(directory / "answers.sqlite", site in ARCHIVES, cases[i:i + 32])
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


def read_site(cache: Path, site: str, cases: list[dict]) -> list[dict]:
    directory = cache / site
    with gzip.open(directory / "pre_reply_quality.json.gz", "rt") as stream:
        data = json.load(stream)
    if data["case_sha256"] != digest(directory / "cases.json"):
        raise ValueError(f"{site}: cached features use different cases")
    rows = []
    for case, row in zip(cases, data["rows"], strict=True):
        if case["id"] != row["id"]:
            raise ValueError(f"{site}: case order differs")
        n = len(row["documents"])
        doc = np.zeros((n, TOP_K, len(DOCUMENT_FEATURES)))
        retrieved = np.zeros((n, TOP_K), dtype=bool)
        for i, candidates in enumerate(row["documents"]):
            if candidates:
                doc[i, :len(candidates)] = candidates
                retrieved[i, :len(candidates)] = True
        choices = np.concatenate((doc, retrieved[:, :, None]), axis=2).reshape(n, -1)
        legacy = np.array(row["inputs"])
        rows.append({
            "site": site, "id": case["id"], "group": case["group"],
            "before": np.array(row["before"]), "after": np.array(row["after"]),
            "legacy": legacy, "rich": np.column_stack((legacy, center(choices))),
            "doc": doc, "retrieved": retrieved, "accepted_rank": np.array(row["accepted_rank"]),
        })
    return rows


def document_design(documents: np.ndarray, valid: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.concatenate(((documents - mean) / scale, valid[:, :, None].astype(float)), axis=2)


def rank_logits(design: np.ndarray, valid: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return np.column_stack((np.where(valid, design @ coef, -np.inf), np.zeros(len(valid))))


def fit_rank_model(rows: list[dict]) -> dict:
    documents = np.concatenate([r["doc"] for r in rows])
    valid = np.concatenate([r["retrieved"] for r in rows])
    targets = np.concatenate([r["accepted_rank"] for r in rows])
    if not np.all(valid[np.flatnonzero(targets < TOP_K), targets[targets < TOP_K]]):
        raise ValueError("A training target lies outside the retrieved list")
    mean = documents[valid].mean(axis=0)
    scale = documents[valid].std(axis=0)
    scale[scale < 1e-12] = 1.0
    design = document_design(documents, valid, mean, scale)
    target_rows = np.arange(len(targets))

    def objective(coef: np.ndarray) -> tuple[float, np.ndarray]:
        scores = rank_logits(design, valid, coef)
        normalizer = logsumexp(scores, axis=1)
        residual = np.exp(scores - normalizer[:, None])
        residual[target_rows, targets] -= 1
        loss = np.sum(normalizer - scores[target_rows, targets]) + 5.0 * np.square(coef[:-1]).sum()
        gradient = np.einsum("qkd,qk->d", design, residual[:, :TOP_K])
        gradient[:-1] += 10.0 * coef[:-1]
        return float(loss), gradient

    optimizer = minimize(objective, np.zeros(design.shape[2]), method="L-BFGS-B", jac=True,
                         options={"maxiter": 300, "ftol": 1e-12})
    if not optimizer.success:
        raise RuntimeError(f"Rank model did not converge: {optimizer.message}")
    return {"mean": mean.tolist(), "scale": scale.tolist(), "weights": optimizer.x.tolist(),
            "rank_counts": np.bincount(targets, minlength=TOP_K + 1).tolist()}


def fit_rich_ridge(rows: list[dict]) -> dict:
    inputs = np.concatenate([r["rich"] for r in rows])
    scale = inputs.std(axis=0)
    scale[scale < 1e-12] = 1.0
    x = inputs / scale
    return {
        "scale": scale.tolist(),
        **{target: fit(x, np.concatenate([center(r[target]) for r in rows]), correction=True).tolist()
           for target in ("before", "after")},
    }


def expected_ndcg(row: dict, model: dict) -> np.ndarray:
    design = document_design(row["doc"], row["retrieved"], np.array(model["mean"]), np.array(model["scale"]))
    scores = rank_logits(design, row["retrieved"], np.array(model["weights"]))
    probabilities = np.exp(scores - logsumexp(scores, axis=1)[:, None])
    return probabilities[:, :TOP_K] @ DISCOUNTS


def score_row(row: dict, frozen: dict, detail: dict, rank: dict, rich: dict) -> dict:
    x = row["legacy"] / frozen["scale"]
    x_rich = row["rich"] / rich["scale"]
    logit = np.array(frozen["semantic"])
    p_detail = expit(x @ logit[:-1] + logit[-1])
    old_effect = p_detail * (x @ detail["weights"] + detail["intercept"])
    estimated = expected_ndcg(row, rank)
    predictions = {
        "direct": x @ frozen["direct"], "before": x @ frozen["before"],
        "rich_direct": x_rich @ rich["after"], "rich_before": x_rich @ rich["before"],
        "rank_probability": estimated, "rank_plus_detail": estimated + old_effect,
    }
    results = {"site": row["site"], "post": row["id"], "group": row["group"],
               "pairs": len(estimated), "observed_best_after": float(row["after"].max())}
    for method, estimate in predictions.items():
        choice = winners(estimate)
        results[method + "_after"] = float(row["after"][choice].mean())
        results[method + "_before"] = float(row["before"][choice].mean())
    target = center(row["before"])
    for method in ("before", "rich_before", "rank_probability"):
        results[method + "_mse"] = float(np.square(center(predictions[method]) - target).mean())
    results["switches_direct"] = int(not np.array_equal(winners(estimated), winners(predictions["direct"])))
    return results


def summarize(rows: list[dict]) -> dict:
    results = {
        "posts": len(rows), "replies": sum(row["pairs"] for row in rows),
        "changes_vs_direct": sum(row["switches_direct"] for row in rows),
        "quality": {
            outcome: {method: float(np.mean([row[f"{method}_{outcome}"] for row in rows])) for method in METHODS}
            for outcome in ("before", "after")
        },
        "forecast_mse": {method: float(np.mean([r[f"{method}_mse"] for r in rows]))
                         for method in ("before", "rich_before", "rank_probability")},
        "observed_best_after": float(np.mean([r["observed_best_after"] for r in rows])),
    }
    results["contrasts"] = {
        f"{left}_vs_{right}_{outcome}": paired(rows, f"{left}_{outcome}", f"{right}_{outcome}")
        for left, right, outcome in (
            ("rank_probability", "direct", "after"), ("rank_probability", "before", "after"),
            ("rank_probability", "before", "before"), ("rank_probability", "before", "mse"),
            ("rich_before", "before", "mse"), ("rank_probability", "rich_before", "mse"),
            ("rank_probability", "rich_direct", "after"), ("rich_direct", "direct", "after"),
            ("rich_before", "rich_direct", "after"), ("rank_plus_detail", "rank_probability", "after"),
        )
    }
    return results


def run(cache: Path) -> dict[str, bytes]:
    frozen = json.loads((PREVIOUS / "summary.json").read_text())["model"]
    detail = json.loads((EFFECT_OUTPUT / "summary.json").read_text())["model"]
    training_cases, _ = load_cases(cache)
    previous_train = read_measurements(cache, training_cases)
    training = [r for s, cases in training_cases.items() for r in read_site(cache, s, cases)]
    for row, prior in zip(training, previous_train, strict=True):
        if (row["site"], row["id"]) != (prior["site"], prior["id"]) or not (
            np.array_equal(row["before"], prior["before"]) and
            np.allclose(row["legacy"], prior["inputs"]["ridge_bm25"], rtol=0, atol=1e-12)
        ):
            raise ValueError("New features changed the original training run")
        row["after"] = prior["after"]
    legacy_coef, scale = train_models(previous_train)["ridge_bm25"]
    if not (np.allclose(scale, frozen["scale"], rtol=0, atol=1e-12) and
            np.allclose(legacy_coef, frozen["direct"], rtol=0, atol=1e-12)):
        raise ValueError("The frozen direct ridge was fitted on different examples")
    rank = fit_rank_model(training)
    rich = fit_rich_ridge(training)

    known_titles = {r["group"] for r in training}
    for site in (APPLE, *REPLY_EFFECT_SITES, *SEMANTIC_SITES, *EFFECT_SITES):
        known_titles.update(c["group"] for c in cases_from(cache, site))
    rows, sources, overlaps = [], {}, {}
    for site, sha in ARCHIVES.items():
        meta = json.loads((cache / site / "source.json").read_text())
        if meta["archive_sha256"] != sha or meta["revision"] != REVISION:
            raise ValueError(f"{site}: unexpected snapshot")
        sources[site] = meta
        candidates = read_site(cache, site, cases_from(cache, site))
        keep = [r for r in candidates if r["group"] not in known_titles]
        overlaps[site] = len(candidates) - len(keep)
        rows.extend(score_row(row, frozen, detail, rank, rich) for row in keep)
    summary = {
        "sources": sources, "excluded_titles": overlaps,
        "training_posts": len(training), "features": DOCUMENT_FEATURES,
        "model": {"rank": rank, "ridge": rich},
        "all": summarize(rows),
        "by_site": {s: summarize([r for r in rows if r["site"] == s]) for s in ARCHIVES},
    }
    group_ids = {}
    for row in rows:
        row["group"] = group_ids.setdefault(row["group"], len(group_ids))
    return {"summary.json": (json.dumps(summary, indent=2) + "\n").encode(), "posts.csv.gz": csv_gzip(rows)}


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
    measure.add_argument("site", choices=(*SITES, *ARCHIVES))
    measure.add_argument("--workers", type=int, default=3)
    score = actions.add_parser("score")
    score.add_argument("cache", type=Path)
    score.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.site, args.archive, args.xml, args.cache)
    elif args.action == "measure":
        measure_site(args.cache, args.site, args.workers)
    else:
        for name, result in run(args.cache).items():
            path = OUTPUT / name
            if args.verify:
                saved = path.read_bytes()
                if name.endswith(".gz"):
                    saved, result = gzip.decompress(saved), gzip.decompress(result)
                if saved != result:
                    raise ValueError(f"{path} differs from stored results")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as file:
                    file.write(result)
