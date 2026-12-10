"""Replay recorded pre-solution clarification comments with a fixed Ask Ubuntu index."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import gzip
import hashlib
import html
from itertools import groupby
import json
from pathlib import Path
import re
import sqlite3
import xml.etree.ElementTree as ET

import numpy as np

from preliminary_retrieval import center, keywords, retrieval_features, search
from qulac_first_question import ROOT, features, fit
from same_corpus_retrieval import csv_gzip, ndcg, winners

SOURCE_REVISION = "0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c"
ARCHIVE_SHA256 = "a41b5d2697443e332e8d0c871d96438befe1fd763a83577dc49af953f815a2b6"
XML_HASHES = {
    "Posts.xml": "01fb5b3fe26b8d6e80e038f7f6c00b84b4bfc9cfc5e5cc4f07437448cc3a28ed",
    "Comments.xml": "b8ed2179b1f53258a8a3a7e4bce1550355fc9d2dadf6c22cca90c0ba761abd1b",
}
OUTPUT = ROOT / "results/askubuntu_replies"
LIMITS = {"train": 3000, "test": 1500}
TAG = re.compile(r"<[^>]*>")
URL = re.compile(r"https?://\S+")
MENTION = re.compile(r"(?<!\w)@\w+")
QUESTION = re.compile(
    r"\b(?:what|which|when|where|why|who|how|do|does|did|can|could|would|is|are|has|have)"
    r"\b[^?!.]{0,300}\?", re.IGNORECASE,
)
UNCERTAIN = re.compile(
    r"\b(?:(?:i\s+)?(?:don['’]?t|do not)\s+(?:know|remember)"
    r"|(?:i\s+am\s+|i['’]m\s+)?not\s+sure"
    r"|(?:i\s+have\s+)?no\s+idea"
    r"|(?:i\s+)?(?:can['’]?t|cannot)\s+remember)\b", re.IGNORECASE,
)
FILLER = {"sorry", "really", "yet", "either", "at", "all", "that", "about", "it",
          "unfortunately", "no", "thanks", "thank", "you"}
METHODS = ("ridge", "ridge_bm25")


@dataclass
class Post:
    owner: str
    title: str
    body: str
    edited: str
    solution: int


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plain(text: str) -> str:
    return " ".join(html.unescape(TAG.sub(" ", text)).split())


def words(text: str, limit: int) -> list[str]:
    return keywords(URL.sub(" ", MENTION.sub(" ", text)))[:limit]


def xml_rows(path: Path):
    events = ET.iterparse(path, events=("start", "end"))
    _, root = next(events)
    for event, elem in events:
        if event == "end" and elem.tag == "row":
            yield elem.attrib
            root.clear()


def build_index(db: sqlite3.Connection, posts_xml: Path) -> tuple[dict, dict, dict]:
    accepted = set()
    candidates = {}
    first_answer = {}
    solution_ids = set()
    previous_id = 0
    db.execute("CREATE VIRTUAL TABLE pages USING fts5(title, lead, tokenize='porter unicode61')")
    for row in xml_rows(posts_xml):
        pid = int(row["Id"])
        if pid <= previous_id:
            raise ValueError("Expected the archived Posts.xml in ascending post-ID order")
        previous_id = pid
        if row["PostTypeId"] == "1" and "AcceptedAnswerId" in row:
            solution = int(row["AcceptedAnswerId"])
            accepted.add(solution)
            if int(row.get("CommentCount", "0")) >= 4 and "OwnerUserId" in row:
                candidates[pid] = Post(row["OwnerUserId"], plain(row["Title"]), plain(row["Body"]),
                                       row.get("LastEditDate", ""), solution)
        if row["PostTypeId"] == "2":
            parent = int(row["ParentId"])
            date = row["CreationDate"]
            if parent in candidates:
                first_answer[parent] = min(first_answer.get(parent, date), date)
            if pid in accepted and (body := plain(row["Body"])):
                db.execute("INSERT INTO pages(rowid,title,lead) VALUES (?,'',?)", (pid, body))
                solution_ids.add(pid)
    db.execute("INSERT INTO pages(pages) VALUES ('optimize')")
    usable = {pid: post for pid, post in candidates.items()
              if post.solution in solution_ids and pid in first_answer}
    stats = {"solutions_indexed": len(solution_ids), "accepted_links": len(accepted),
             "posts_with_four_comments_and_solution": len(usable)}
    return usable, first_answer, stats


def classify_reply(reply: str) -> tuple[str, str]:
    reply = MENTION.sub(" ", reply)
    cleaned = UNCERTAIN.sub(" ", reply)
    if not UNCERTAIN.search(reply):
        return "other", cleaned
    remainder = set(re.findall(r"[a-z0-9]+", cleaned.lower()))
    if not remainder - FILLER:
        return "unknown", ""
    return "uncertain_with_text", cleaned


def pairs(comments: list[tuple], owner: str) -> list[dict]:
    result = {}
    pending = []
    for by_owner, block in groupby(sorted(comments), key=lambda row: row[2] == owner):
        group = list(block)
        if by_owner and len(pending) == 1:
            date, cid, speaker, question = pending[0]
            if speaker and QUESTION.search(URL.sub(" ", MENTION.sub(" ", question))):
                reply = " ".join(row[3] for row in group)
                kind, _ = classify_reply(reply)
                result.setdefault(question.casefold(), {
                    "comment": cid, "date": date, "question": question, "reply": reply, "kind": kind,
                })
        pending = [] if by_owner else group
    return list(result.values())


def hash_int(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode()).digest(), "big")


def select_cases(posts: dict, first_answer: dict, comments_xml: Path) -> tuple[dict, dict]:
    comments = defaultdict(list)
    for row in xml_rows(comments_xml):
        pid = int(row["PostId"])
        if pid in posts and row["CreationDate"] < first_answer[pid]:
            comments[pid].append((row["CreationDate"], int(row["Id"]), row.get("UserId"),
                                  plain(row["Text"])))
    by_split = defaultdict(list)
    gates = Counter()
    for pid, thread in comments.items():
        post = posts[pid]
        menu = pairs(thread, post.owner)
        if len(menu) < 2:
            continue
        gates["two_pairs_before_solution"] += 1
        if post.edited and post.edited >= menu[0]["date"]:
            continue
        group = " ".join(keywords(post.title))
        if not group:
            continue
        test = hash_int(f"askubuntu-replies-v1/{group}") % 4 == 0
        case = {"id": pid, "group": group, "query": f"{post.title} {post.body}",
                "solution": post.solution, "menu": menu}
        by_split["test" if test else "train"].append(case)
    chosen = {split: sorted(by_split[split], key=lambda c: hash_int(f"post/{c['id']}"))[:limit]
              for split, limit in LIMITS.items()}
    return chosen, dict(gates)


def inventory(cases: list[dict]) -> dict:
    return {
        "posts": len(cases),
        "groups": len({case["group"] for case in cases}),
        "pairs": dict(Counter(pair["kind"] for case in cases for pair in case["menu"])),
        "posts_with_unknown": sum(any(p["kind"] == "unknown" for p in case["menu"]) for case in cases),
        "posts_with_uncertain_text": sum(any(p["kind"] == "uncertain_with_text" for p in case["menu"])
                                         for case in cases),
    }


def prepare(source: Path, cache: Path) -> None:
    posts_path, comments_path = source / "Posts.xml", source / "Comments.xml"
    if {path.name: digest(path) for path in (posts_path, comments_path)} != XML_HASHES:
        raise ValueError("The XML files do not match the pinned Ask Ubuntu snapshot")
    cache.mkdir()
    with closing(sqlite3.connect(cache / "answers.sqlite")) as db, db:
        posts, first_answer, stats = build_index(db, posts_path)
    print("Index built.", stats, flush=True)
    splits, gates = select_cases(posts, first_answer, comments_path)
    metadata = {
        "source_revision": SOURCE_REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "xml_sha256": XML_HASHES,
        **stats, **gates,
        "splits": {split: inventory(cases) for split, cases in splits.items()},
    }
    (cache / "cases.json").write_text(json.dumps(splits))
    (cache / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


def measure(db: sqlite3.Connection, cases: list[dict], split: str) -> list[dict]:
    rows = []
    for i, case in enumerate(cases, start=1):
        query = case["query"]
        base_words = words(query, 20)
        baseline = search(db, base_words)
        text, retrieval, before, after = [], [], [], []
        goal = {case["solution"]}
        for pair in case["menu"]:
            question = pair["question"]
            joint = list(dict.fromkeys([*base_words, *words(question, 10)]))
            ranked = search(db, joint)
            kind, cleaned = classify_reply(pair["reply"])
            assert kind == pair["kind"]
            expanded = list(dict.fromkeys([*joint, *words(cleaned, 10)]))
            with_reply = search(db, expanded) if expanded != joint else ranked
            text.append(features(query, question)[1:])
            retrieval.append(retrieval_features(baseline, ranked))
            before.append(ndcg(ranked, goal))
            after.append(ndcg(with_reply, goal))
        basic = center(np.array(text))
        rows.append({
            "id": case["id"], "group": case["group"], "menu": case["menu"],
            "inputs": {"ridge": basic, "ridge_bm25": np.column_stack([basic, center(np.array(retrieval))])},
            "query_only": ndcg(baseline, goal), "before": np.array(before), "after": np.array(after),
        })
        if i % 100 == 0 or i == len(cases):
            print(f"{split}: {i}/{len(cases)}", flush=True)
    return rows


def train_models(rows: list[dict]) -> dict:
    target = np.concatenate([center(row["after"]) for row in rows])
    fits = {}
    for method in METHODS:
        x = np.concatenate([row["inputs"][method] for row in rows])
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1
        fits[method] = fit(x / scale, target, correction=True), scale
    return fits


def test_rows(rows: list[dict], fits: dict) -> tuple[list[dict], list[dict]]:
    scores, replies = [], []
    for row in rows:
        y = row["after"]
        kinds = {pair["kind"] for pair in row["menu"]}
        values = {method: float(y[winners((row["inputs"][method] / scale) @ weights)].mean())
                  for method, (weights, scale) in fits.items()}
        scores.append({
            "post": row["id"], "group": row["group"], "pairs": len(y),
            "has_unknown": int("unknown" in kinds), "has_uncertain_text": int("uncertain_with_text" in kinds),
            "query_only": row["query_only"], "uniform": float(y.mean()), "oracle": float(y.max()), **values,
        })
        for pair, before, after in zip(row["menu"], row["before"], y, strict=True):
            replies.append({"post": row["id"], "comment": pair["comment"], "kind": pair["kind"],
                            "without_reply": float(before), "with_reply": float(after)})
    return scores, replies


def model_summary(rows: list[dict]) -> dict:
    if not rows:
        return {"posts": 0, "groups": 0}
    deltas = np.array([row["ridge_bm25"] - row["ridge"] for row in rows])
    grouped = defaultdict(list)
    for row, delta in zip(rows, deltas, strict=True):
        grouped[row["group"]].append(delta)
    group_stats = np.array([(sum(values), len(values)) for values in grouped.values()])
    rng = np.random.default_rng(20261211)
    resamples = rng.integers(len(group_stats), size=(10000, len(group_stats)))
    weighted = group_stats[resamples].sum(axis=1)
    interval = np.quantile(weighted[:, 0] / weighted[:, 1], [0.025, 0.975])
    return {
        "posts": len(rows), "groups": len(group_stats),
        "ndcg": {m: float(np.mean([row[m] for row in rows]))
                 for m in ("query_only", "uniform", *METHODS, "oracle")},
        "delta": float(deltas.mean()), "ci95": interval.tolist(),
        "better": int((deltas > 1e-12).sum()), "worse": int((deltas < -1e-12).sum()),
    }


def reply_summary(rows: list[dict]) -> dict:
    result = {}
    for kind in sorted({row["kind"] for row in rows}):
        subset = [row for row in rows if row["kind"] == kind]
        changes = np.array([row["with_reply"] - row["without_reply"] for row in subset])
        result[kind] = {
            "pairs": len(subset), "posts": len({r["post"] for r in subset}),
            "delta_with_reply": float(changes.mean()),
            "better": int((changes > 1e-12).sum()), "worse": int((changes < -1e-12).sum()),
        }
    return result


def score(cache: Path, output: Path, verify: bool) -> None:
    if not verify and output.exists():
        raise FileExistsError(output)
    cases = json.loads((cache / "cases.json").read_text())
    source = json.loads((cache / "source.json").read_text())
    if source["xml_sha256"] != XML_HASHES:
        raise ValueError("The prepared index uses a different Ask Ubuntu snapshot")
    if not all(cases.values()):
        raise ValueError("No suitable train/test menus")
    with closing(sqlite3.connect((cache / "answers.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        train = measure(db, cases["train"], "train")
        test = measure(db, cases["test"], "test")
    fits = train_models(train)
    rows, replies = test_rows(test, fits)
    report = {
        "source": source, "all": model_summary(rows),
        "menus_with_unknown": model_summary([r for r in rows if r["has_unknown"]]),
        "menus_with_uncertain_text": model_summary([r for r in rows if r["has_uncertain_text"]]),
        "recorded_reply_effect": reply_summary(replies),
        "fits": {m: {"weights": w.tolist(), "scale": s.tolist()} for m, (w, s) in fits.items()},
    }
    # Keep only numeric outcomes and public post/comment IDs in Git.
    groups = {}
    for row in rows:
        group = row["group"]
        row["group"] = groups.setdefault(group, len(groups))
    files = {"summary.json": (json.dumps(report, indent=2) + "\n").encode(),
             "posts.csv.gz": csv_gzip(rows), "replies.csv.gz": csv_gzip(replies)}
    if verify:
        for name, value in files.items():
            saved = (output / name).read_bytes()
            if name.endswith(".gz"):
                saved, value = gzip.decompress(saved), gzip.decompress(value)
            if saved != value:
                raise ValueError(f"{name} differs from the saved result")
        print("Saved results reproduced.")
    else:
        output.mkdir()
        for name, value in files.items():
            (output / name).write_bytes(value)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("cache", type=Path)
    run = sub.add_parser("score")
    run.add_argument("cache", type=Path)
    run.add_argument("--output", type=Path, default=OUTPUT)
    run.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.cache)
    else:
        score(args.cache, args.output, args.verify)
