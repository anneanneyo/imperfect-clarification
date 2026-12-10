"""Fit two question rankers on search outcomes from one AmbigDocs index."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
from urllib.request import urlopen

import numpy as np

from preliminary_retrieval import FEATURE_NAMES, TOP_K, center, keywords, retrieval_features, search
from qulac_first_question import ROOT, features, fit

sys.path.insert(0, str(ROOT))
from ml.prepare_data import extra_features

REVISION = "19d318a5e6717f63b9b864aa804bc57f69e824df"
SOURCE = f"https://huggingface.co/datasets/yoonsanglee/AmbigDocs/resolve/{REVISION}"
HASHES = {
    "train": "3f444cc04609137a5e2fd5658c59f862686d31530ab1b4626467ef3836d94f69",
    "dev": "43ab72b880337fac6442ea04accbda38d6a8e785eb2db4970585fac7ae775d68",
    "test": "af8df2cce44771714b1954f57e801876446b54cd250e332406a6928368638000",
}
SIZES = {"train": 4000, "test": 2000}
CACHE = Path.home() / ".cache/clarification-research/ambigdocs"
ARTIFACTS = ROOT / "results/same_corpus_retrieval"
REPLY_PROBABILITY = 0.5
RIDGES = ("ridge", "ridge_bm25", "lexical_ridge", "lexical_ridge_bm25")
DISCOUNTS = 1 / np.log2(np.arange(2, TOP_K + 2))
IDEAL = np.cumsum(DISCOUNTS)


@dataclass
class Case:
    qid: int
    group: str
    query: str
    relevant: dict[str, set[int]]


@dataclass
class Measurements:
    case: Case
    lexical: np.ndarray
    bm25: np.ndarray
    answered: np.ndarray
    unanswered: np.ndarray
    query_only: float

    def targets(self, fallback: str) -> np.ndarray:
        missing = self.unanswered if fallback == "preliminary" else self.query_only
        return REPLY_PROBABILITY * self.answered + (1 - REPLY_PROBABILITY) * missing

    def inputs(self) -> dict[str, np.ndarray]:
        basic = self.lexical[:, :-5]
        return {
            "ridge": basic,
            "ridge_bm25": np.column_stack([basic, self.bm25]),
            "lexical_ridge": self.lexical,
            "lexical_ridge_bm25": np.column_stack([self.lexical, self.bm25]),
        }


def canonical(name: str) -> str:
    return " ".join(name.casefold().split())


def source_rows(cache: Path, split: str, download: bool) -> list[dict]:
    path = cache / f"{split}.json"
    if download and not path.exists():
        with urlopen(f"{SOURCE}/{path.name}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != HASHES[split]:
            raise ValueError(f"{path.name}: downloaded data have the wrong SHA-256")
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[split]:
        raise ValueError(f"{path.name}: expected the pinned AmbigDocs release")
    return json.loads(data)


def sample(cases: list[Case], limit: int) -> list[Case]:
    ordered = sorted(cases, key=lambda case: hashlib.sha256(
        f"same-corpus-v1/{case.qid}".encode()).digest())
    by_group = {}
    for case in ordered:
        if len(case.relevant) >= 2:
            by_group.setdefault(case.group, case)
    if len(by_group) < limit:
        raise ValueError("Too few independent eligible cases")
    return list(by_group.values())[:limit]


def check_split(train: list[Case], test: list[Case]) -> None:
    def identities(cases: list[Case]) -> tuple[set, set, set, set]:
        return (
            {case.qid for case in cases},
            {case.group for case in cases},
            {title for case in cases for title in case.relevant},
            {pid for case in cases for ids in case.relevant.values() for pid in ids},
        )

    if any(a & b for a, b in zip(identities(train), identities(test), strict=True)):
        raise ValueError("Train and test overlap")


def load_cases(db: sqlite3.Connection, cache: Path, download: bool) -> tuple[dict, dict]:
    passages = {}
    splits = {}
    totals = {}
    for split in HASHES:
        rows = source_rows(cache, split, download)
        totals[split] = len(rows)
        cases = []
        for row in rows:
            relevant = defaultdict(set)
            for doc in row["documents"]:
                title, passage = doc["title"], doc["text"]
                title_key, pid = canonical(title), int(doc["pid"])
                if passages.setdefault(pid, (title, passage, title_key)) != (title, passage, title_key):
                    raise ValueError(f"Different content for passage {pid}")
                relevant[title_key].add(pid)
            group = canonical(row["ambiguous_entity"]).removesuffix(" (disambiguation)")
            cases.append(Case(row["qid"], group, row["question"], dict(sorted(relevant.items()))))
        if split in SIZES:
            splits[split] = cases
    check_split(splits["train"], splits["test"])
    with db:
        db.execute("""CREATE VIRTUAL TABLE pages USING fts5(
            title, lead, entity UNINDEXED, tokenize='porter unicode61')""")
        db.executemany("INSERT INTO pages(rowid,title,lead,entity) VALUES (?,?,?,?)",
                       ((pid, *passages[pid]) for pid in sorted(passages)))
        db.execute("INSERT INTO pages(pages) VALUES ('optimize')")
    sampled = {split: sample(splits[split], SIZES[split]) for split in SIZES}
    return sampled, {"source_rows": totals, "passages": len(passages)}


def restricted_search(db: sqlite3.Connection, words: list[str], title: str, include: bool):
    if not words:
        return []
    condition = "=" if include else "<>"
    match = " OR ".join(f'"{word}"' for word in words)
    return db.execute(
        f"""SELECT rowid, -bm25(pages, 2.0, 1.0) AS score
            FROM pages WHERE pages MATCH ? AND entity {condition} ?
            ORDER BY score DESC, rowid LIMIT ?""",
        (match, title, TOP_K),
    ).fetchall()


def ndcg(ranking: list[tuple[int, float]], relevant: set[int]) -> float:
    gain = sum(DISCOUNTS[i] for i, (pid, _) in enumerate(ranking) if pid in relevant)
    return float(gain / IDEAL[min(TOP_K, len(relevant)) - 1])


def measure_case(db: sqlite3.Connection, case: Case) -> Measurements:
    words = keywords(case.query)
    baseline = search(db, words)
    labels = case.relevant
    query_only = np.mean([ndcg(baseline, relevant) for relevant in labels.values()])
    lexical, bm25, answered, unanswered = [], [], [], []
    for title in labels:
        question = f"Do you mean {title}?"
        lexical.append(features(case.query, question)[1:] + extra_features(case.query, question))
        joint = list(dict.fromkeys([*words, *keywords(title)]))
        preliminary = search(db, joint)
        bm25.append(retrieval_features(baseline, preliminary))
        yes = restricted_search(db, joint, title, include=True)
        no = restricted_search(db, words, title, include=False)
        answered.append(np.mean([ndcg(yes if title == intent else no, relevant)
                                 for intent, relevant in labels.items()]))
        unanswered.append(np.mean([ndcg(preliminary, relevant) for relevant in labels.values()]))
    return Measurements(case, center(np.array(lexical)), center(np.array(bm25)),
                        np.array(answered), np.array(unanswered), float(query_only))


def measure_split(db: sqlite3.Connection, split: str, cases: list[Case]) -> list[Measurements]:
    measurements = []
    for i, case in enumerate(cases, start=1):
        measurements.append(measure_case(db, case))
        if i % 500 == 0:
            print(f"{split}: {i}/{len(cases)}", flush=True)
    return measurements


def winners(scores: np.ndarray) -> np.ndarray:
    return scores >= scores.max() - 1e-12


def train_models(train: list[Measurements], fallback: str) -> dict:
    inputs = [row.inputs() for row in train]
    target = np.concatenate([center(row.targets(fallback)) for row in train])
    models = {}
    for method in RIDGES:
        x = np.concatenate([menu[method] for menu in inputs])
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1
        models[method] = fit(x / scale, target, correction=True), scale
    return models


def evaluate(test: list[Measurements], fallback: str, models: dict) -> list[dict]:
    results = []
    for item in test:
        y = item.targets(fallback)
        x = item.inputs()
        choices = {method: winners((x[method] / scale) @ weights)
                   for method, (weights, scale) in models.items()}
        record = {
            "qid": item.case.qid,
            "questions": len(y),
            "query_only": item.query_only,
            "uniform": float(y.mean()),
            "oracle": float(y.max()),
            "oracle_changed_vs_always_answered": int(not (winners(y) & winners(item.answered)).any()),
            "ridge_choice_changed": int(not np.array_equal(choices["ridge"], choices["ridge_bm25"])),
        }
        for method, choice in choices.items():
            record[method] = float(y[choice].mean())
            record[method + "_answered"] = float(item.answered[choice].mean())
            missing = item.unanswered if fallback == "preliminary" else np.full(len(y), item.query_only)
            record[method + "_unanswered"] = float(missing[choice].mean())
        results.append(record)
    return results


def compare(rows: list[dict], baseline: str, enhanced: str) -> dict:
    delta = np.array([row[enhanced] - row[baseline] for row in rows])
    rng = np.random.default_rng(20261211)
    bootstrap = np.concatenate([rng.choice(delta, (500, len(delta)), replace=True).mean(axis=1)
                                for _ in range(20)])
    return {
        "delta": round(float(delta.mean()), 10),
        "ci95": np.round(np.quantile(bootstrap, [0.025, 0.975]), 10).tolist(),
        "better": int((delta > 1e-12).sum()),
        "equal": int((np.abs(delta) <= 1e-12).sum()),
        "worse": int((delta < -1e-12).sum()),
    }


def summarize(rows: list[dict], models: dict) -> dict:
    score_columns = ["query_only", "uniform", "oracle"] + [
        method + suffix for method in RIDGES for suffix in ("", "_answered", "_unanswered")]
    return {
        "ndcg": {name: round(float(np.mean([row[name] for row in rows])), 10)
                 for name in score_columns},
        "ridge_bm25_minus_ridge": compare(rows, "ridge", "ridge_bm25"),
        "lexical_bm25_minus_lexical": compare(rows, "lexical_ridge", "lexical_ridge_bm25"),
        "ridge_choice_changed": sum(row["ridge_choice_changed"] for row in rows),
        "oracle_changed_vs_always_answered": sum(row["oracle_changed_vs_always_answered"] for row in rows),
        "fits": {method: {"weights": np.round(w, 10).tolist(), "scale": np.round(s, 10).tolist()}
                 for method, (w, s) in models.items()},
    }


def csv_gzip(rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: f"{v:.10f}" if isinstance(v, float) else v for key, v in row.items()})
    return gzip.compress(stream.getvalue().encode(), mtime=0)


def run(cache: Path, download: bool) -> dict[str, bytes]:
    with sqlite3.connect(":memory:") as db:
        cases, provenance = load_cases(db, cache, download)
        train, test = (measure_split(db, split, cases[split]) for split in SIZES)
    summary = {
        "source_revision": REVISION,
        "source_sha256": HASHES,
        **provenance,
        "topics": {split: len(items) for split, items in cases.items()},
        "candidates": {split: sum(len(case.relevant) for case in items) for split, items in cases.items()},
        "reply_probability": REPLY_PROBABILITY,
        "retrieval_columns": FEATURE_NAMES,
        "evaluation": {},
    }
    test_rows = []
    for fallback in ("preliminary", "query_only"):
        models = train_models(train, fallback)
        rows = evaluate(test, fallback, models)
        summary["evaluation"][fallback] = summarize(rows, models)
        test_rows.extend({"fallback": fallback, **row} for row in rows)
    return {
        "summary.json": (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode(),
        "test.csv.gz": csv_gzip(test_rows),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=ARTIFACTS)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and args.output.exists():
        parser.error(f"{args.output} already exists, use --verify or choose a new output directory")
    args.cache.mkdir(parents=True, exist_ok=True)
    artifacts = run(args.cache, args.download)
    if args.verify:
        for name, result in artifacts.items():
            saved = (args.output / name).read_bytes()
            if name.endswith(".gz"):
                result, saved = gzip.decompress(result), gzip.decompress(saved)
            if result != saved:
                raise ValueError(f"{name} differs from the saved result")
        print("Saved results reproduced.")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, result in artifacts.items():
            (args.output / name).write_bytes(result)
