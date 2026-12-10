"""Predict a question's value using BM25 signals available before the answer."""
from argparse import ArgumentParser
import bz2
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import xml.etree.ElementTree as ET

import numpy as np

from qulac_first_question import ROOT, fit
from search_availability_transfer import fold

DATASETS = ("qulac", "clariq")
TOP_K = 10
FEATURE_NAMES = ("best_score", "mean_score", "score_sd", "score_gap", "coverage", "query_overlap")
METHODS = ("uniform", "original_ridge", "text", "retrieval", "text_retrieval", "oracle")
TOKENS = re.compile(r"[a-z0-9]+")
SECTION = re.compile(r"(?m)^\s*==+[^=]")
TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
REF = re.compile(r"<ref\b[^>]*>.*?</ref>", re.IGNORECASE | re.DOTALL)
LINK = re.compile(r"\[\[([^\[\]]+)\]\]")
TAG = re.compile(r"<[^>]*>")
STOP = set("""
a an the to of and or in on for from at by with as is are am was were be been being has have
had of it its there this that these those about which who where what why how when can could
would should do does did you your yours i me my we our they their them he his she her
interested looking want seeking like know information tell please get looking need find
""".split())


def lead_words(text: str) -> str:
    lead = SECTION.split(text[:50_000], maxsplit=1)[0]
    lead = REF.sub(" ", lead)
    while TEMPLATE.search(lead):
        lead = TEMPLATE.sub(" ", lead)

    def label(match: re.Match) -> str:
        value = match[1]
        if value.lower().startswith(("file:", "image:", "category:")):
            return " "
        return value.split("|")[-1]

    lead = TAG.sub(" ", LINK.sub(label, lead))
    return " ".join(TOKENS.findall(lead.lower())[:200])


def articles(dump: Path):
    with bz2.open(dump, "rb") as stream:
        events = ET.iterparse(stream, events=("start", "end"))
        _, root = next(events)
        namespace = root.tag.partition("}")[0] + "}" if root.tag.startswith("{") else ""
        for event, elem in events:
            if event != "end" or elem.tag != namespace + "page":
                continue
            if elem.findtext(namespace + "ns") == "0" and elem.find(namespace + "redirect") is None:
                title = elem.findtext(namespace + "title", "")
                text = elem.findtext(f"{namespace}revision/{namespace}text", "")
                if not text.lstrip().lower().startswith("#redirect"):
                    yield int(elem.findtext(namespace + "id")), title, lead_words(text)
            elem.clear()
            root.clear()


def create_index(dump: Path, index: Path) -> dict:
    if index.exists():
        raise FileExistsError(index)

    db = sqlite3.connect(index)
    try:
        with db:
            db.execute("CREATE VIRTUAL TABLE pages USING fts5(title, lead, tokenize='porter unicode61')")
            db.executemany("INSERT INTO pages(rowid,title,lead) VALUES (?,?,?)", articles(dump))
            db.execute("INSERT INTO pages(pages) VALUES ('optimize')")
        count = db.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    finally:
        db.close()

    with dump.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if not count:
        raise ValueError("No articles indexed")
    return {"dump_file": dump.name, "dump_bytes": dump.stat().st_size, "dump_sha256": digest,
            "articles": count, "sqlite_version": sqlite3.sqlite_version}


def keywords(text: str) -> list[str]:
    return list(dict.fromkeys(t for t in TOKENS.findall(text.lower()) if t not in STOP))


def search(db: sqlite3.Connection, words: list[str]) -> list[tuple[int, float]]:
    if not words:
        return []
    query = " OR ".join(f'"{word}"' for word in words)
    return db.execute(
        """
        SELECT rowid, -bm25(pages, 2.0, 1.0) AS score
        FROM pages WHERE pages MATCH ?
        ORDER BY score DESC, rowid
        LIMIT ?
        """,
        (query, TOP_K),
    ).fetchall()


def retrieval_features(base: list[tuple[int, float]], results: list[tuple[int, float]]) -> list[float]:
    if not results:
        return [0.0] * len(FEATURE_NAMES)
    ids, values = zip(*results)
    overlap = len({article for article, _ in base}.intersection(ids))
    stats = (values[0], float(np.mean(values)), float(np.std(values)), values[0] - values[-1])
    return [*np.log1p(stats), len(ids) / TOP_K, overlap / TOP_K]


def extract(index: Path, cache: Path, output: Path) -> None:
    db = sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        with output.open("x", newline="") as file:
            csv_out = csv.writer(file, lineterminator="\n")
            csv_out.writerow(("dataset", "topic", "question", *FEATURE_NAMES))
            for dataset in DATASETS:
                menus = json.loads((cache / f"{dataset}_public_menus_v1.json").read_text())
                for menu in menus:
                    query_words = keywords(menu["query"])
                    base = search(db, query_words)
                    for question_id, question in menu["questions"]:
                        joint = list(dict.fromkeys([*query_words, *keywords(question)]))
                        ranking = search(db, joint)
                        csv_out.writerow((dataset, menu["topic"], question_id,
                                          *retrieval_features(base, ranking)))
    finally:
        db.close()


@dataclass
class Menu:
    dataset: str
    topic: int
    original: np.ndarray
    inputs: dict[str, np.ndarray]
    y: np.ndarray
    candidates_with_hits: int


def center(x):
    return x - x.mean(axis=0)


def load_menus(path: Path) -> list[Menu]:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    lookup = {(r["dataset"], int(r["topic"]), int(r["question"])):
              [float(r[name]) for name in FEATURE_NAMES] for r in rows}
    assert len(lookup) == len(rows) == 2905
    with np.load(ROOT / "ml/menus.npz", allow_pickle=False) as data:
        dataset, topic, question = data["dataset"], data["topic"], data["question"]
        assert set(zip(dataset, topic, question, strict=True)) == lookup.keys()
        x, y = data["features"][:, :20], data["quality"]
    menus = []
    for group in DATASETS:
        for t in sorted(set(topic[dataset == group])):
            use = (dataset == group) & (topic == t)
            original = center(x[use])
            retrieval = np.array([lookup[group, t, q] for q in question[use]])
            inputs = {
                "text": original,
                "retrieval": center(retrieval),
                "text_retrieval": np.column_stack([original, center(retrieval)]),
            }
            menus.append(Menu(group, int(t), original, inputs, y[use],
                              int(np.sum(retrieval[:, 4] > 0))))
    return menus


def train_and_score(menus: list[Menu]) -> tuple[list[dict], dict[str, np.ndarray]]:
    qulac = [m for m in menus if m.dataset == "qulac"]
    rows = []
    for partition in range(6):
        external = partition == 5
        training = [m for m in qulac if external or fold(m.topic) != partition]
        test = ([m for m in menus if m.dataset == "clariq"] if external else
                [m for m in qulac if fold(m.topic) == partition])
        y = np.concatenate([center(m.y) for m in training])
        original = fit(np.concatenate([m.original for m in training]), y, correction=True)
        models = {}
        for method in ("text", "retrieval", "text_retrieval"):
            x = np.concatenate([m.inputs[method] for m in training])
            scale = x.std(axis=0)
            scale[scale < 1e-12] = 1
            models[method] = fit(x / scale, y, correction=True), scale
        for menu in test:
            observed = menu.y.mean(axis=1)
            predictions = {
                "uniform": np.zeros(len(observed)),
                "original_ridge": (menu.original @ original).mean(axis=1),
                "oracle": observed,
            }
            for method, (weights, scale) in models.items():
                predictions[method] = ((menu.inputs[method] / scale) @ weights).mean(axis=1)
            row = dict(dataset=menu.dataset, topic=menu.topic, questions=len(observed),
                       questions_with_hits=menu.candidates_with_hits)
            for method in METHODS:
                pred = predictions[method]
                best = pred >= pred.max() - 1e-12
                row[method] = float(observed[best].mean())
            rows.append(row)

    # Export coefficients for the fit on all Qulac topics.
    weights = {f"{m}_{k}": a for m, vv in models.items() for k, a in zip(("weights", "scale"), vv)}
    return rows, weights


def summarize(rows: list[dict]) -> dict:
    source = ROOT / "results/search_availability_transfer.csv"
    with source.open(newline="") as file:
        prior = {(x["dataset"], int(x["topic"])): x for x in csv.DictReader(file)}
    assert len(rows) == len(prior)
    for row in rows:
        historic = prior[row["dataset"], row["topic"]]
        for new, old in [("uniform", "uniform"), ("original_ridge", "mixed"), ("oracle", "best")]:
            assert abs(float(historic[old]) - row[new]) < 1e-12
    summary = {}
    for dataset in DATASETS:
        group = [r for r in rows if r["dataset"] == dataset]
        scores = {m: np.array([r[m] for r in group]) for m in METHODS}

        differences = scores["text_retrieval"] - scores["text"]
        rng = np.random.default_rng(20261210)
        replicate = rng.choice(differences, (10_000, len(group)), replace=True).mean(axis=1)
        summary[dataset] = dict(
            topics=len(group),
            candidates=sum(r["questions"] for r in group),
            candidates_with_hits=sum(r["questions_with_hits"] for r in group),
            ndcg={m: float(v.mean()) for m, v in scores.items()},
            text_retrieval_minus_text=float(differences.mean()),
            paired_ci95=np.quantile(replicate, [.025, .975]).tolist(),
            signs=dict(Counter("better" if v > 1e-12 else "worse" if v < -1e-12 else "tie"
                               for v in differences)),
        )
    return summary


def evaluate(features: Path, output: Path) -> None:
    rows, weights = train_and_score(load_menus(features))
    summary = summarize(rows)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "topic_scores.csv").open("x", newline="") as file:
        table = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    with (output / "summary.json").open("x") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    np.savez_compressed(output / "ridge.npz", **weights)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    index = steps.add_parser("index")
    index.add_argument("dump", type=Path)
    index.add_argument("index", type=Path)
    signals = steps.add_parser("features")
    signals.add_argument("index", type=Path)
    signals.add_argument("menus_cache", type=Path)
    signals.add_argument("output", type=Path)
    results = steps.add_parser("evaluate")
    results.add_argument("features", type=Path)
    results.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.step == "index":
        print(json.dumps(create_index(args.dump, args.index), indent=2))
    elif args.step == "features":
        extract(args.index, args.menus_cache, args.output)
    else:
        evaluate(args.features, args.output_dir)
