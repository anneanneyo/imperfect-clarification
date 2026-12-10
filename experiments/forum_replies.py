"""Replay natural clarification replies from two Stack Exchange archives."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
import gzip
from itertools import groupby
import json
from pathlib import Path
import re
import sqlite3

import numpy as np

from askubuntu_replies import (
    FILLER, MENTION, QUESTION, URL, classify_reply, digest, hash_int, measure, model_summary,
    plain, test_rows, train_models, xml_rows,
)
from preliminary_retrieval import keywords
from qulac_first_question import ROOT
from recorded_reply_checks import mean_change, read_gzip
from same_corpus_retrieval import csv_gzip

SITES = ("superuser.com", "unix.stackexchange.com")
REVISION = "0bea7f6680d8ce12e1bfa6d8762d62ac3d44fd1c"
ARCHIVES = {
    "superuser.com": "615e7d20066023d4f60088e296c7e1c2f3723ae64b97e0035a02a3109937419a",
    "unix.stackexchange.com": "4981ca1331decbda596e75b0a5e90e22535c82e2d30021c221344895b6a9a356",
}
OUTPUT = ROOT / "results/forum_replies"
UNCERTAIN = re.compile(
    r"\b(?:(?:i\s+)?(?:don['’]?t|do\s+not|dunno)\s+(?:know|remember)"
    r"|i\s+dunno|dunno"
    r"|(?:i\s+am\s+|i['’]?m\s+)?not\s+(?:(?:really|quite|completely|exactly|entirely)\s+)?sure"
    r"|(?:i\s+have\s+)?no\s+(?:idea|clue)"
    r"|(?:i\s+)?(?:can['’]?t|cannot)\s+remember)\b", re.IGNORECASE,
)
HOW_TO_CHECK = re.compile(
    r"^\W*(?:(?:but|so)\s+)?how\s+(?:to|(?:do|can|could|should|would)\s+i)\s+"
    r"(?:check|find|tell|determine|verify|see|know)\b[^.!?;]{0,80}\??\W*$", re.IGNORECASE,
)
EXTRA_QUESTIONS = re.compile(r"(?:\?|\band\b)\s+(?:what|which|when|where|why|who|how|do|does|did|"
                             r"can|could|would|is|are|has|have)\b", re.IGNORECASE)


def reply_text(reply: str) -> tuple[str, str]:
    """Screen for review and form the text sent to retrieval."""
    reply = MENTION.sub(" ", reply)
    match = UNCERTAIN.search(reply)
    if not match:
        return "other", reply
    clean = UNCERTAIN.sub(" ", reply)
    remainder = set(re.findall(r"[a-z0-9]+", clean.lower())) - FILLER
    if not remainder or HOW_TO_CHECK.fullmatch(clean):
        return "short_unknown", ""
    leading = set(re.findall(r"[a-z0-9]+", reply[:match.start()].lower()))
    if leading <= FILLER and len(re.findall(r"[a-z0-9]+", clean.lower())) <= 12:
        return "short_unknown", clean
    return "uncertainty", clean


def make_index(db: sqlite3.Connection, path: Path) -> tuple[dict, dict, dict]:
    questions, branches, solution_dates = {}, {}, {}
    accepted = set()
    previous_id = 0
    db.execute("CREATE VIRTUAL TABLE pages USING fts5(title,lead,tokenize='porter unicode61')")
    for row in xml_rows(path):
        pid = int(row["Id"])
        if pid <= previous_id:
            raise ValueError("Expected the archived Posts.xml in ascending post-ID order")
        previous_id = pid
        if row["PostTypeId"] == "1" and "AcceptedAnswerId" in row:
            solution = int(row["AcceptedAnswerId"])
            accepted.add(solution)
            if row.get("OwnerUserId"):
                questions[pid] = (row["OwnerUserId"], solution, int(row.get("CommentCount", "0")) >= 4)
        if row["PostTypeId"] == "2":
            parent = int(row["ParentId"])
            if pid in accepted and (body := plain(row["Body"])):
                db.execute("INSERT INTO pages(rowid,title,lead) VALUES (?,'',?)", (pid, body))
                solution_dates[pid] = row["CreationDate"]
            if parent in questions and int(row.get("CommentCount", "0")) >= 4:
                branches[pid] = parent
    db.execute("INSERT INTO pages(pages) VALUES ('optimize')")
    return questions, branches, solution_dates


def comment_pairs(comments: list[tuple], owner: str) -> list[dict]:
    menu = {}
    previous = []
    for authored, block in groupby(sorted(comments), key=lambda row: row[2] == owner):
        block = list(block)
        if authored and len(previous) == 1:
            date, cid, speaker, question = previous[0]
            if speaker and QUESTION.search(URL.sub(" ", MENTION.sub(" ", question))):
                reply = block[0][3]
                kind, search_text = reply_text(reply)
                menu.setdefault(question.casefold(), {
                    "date": date, "comment": cid, "question": question, "reply": reply,
                    "kind": kind, "search_text": search_text,
                })
        previous = [] if authored else block
    return list(menu.values())


def find_menus(questions: dict, branches: dict, solution_dates: dict, path: Path) -> dict:
    parents = {pid: pid for pid, (_, _, direct) in questions.items() if direct}
    parents.update(branches)
    threads = defaultdict(list)
    for row in xml_rows(path):
        branch = int(row["PostId"])
        if branch not in parents:
            continue
        _, solution, _ = questions[parents[branch]]
        if solution in solution_dates and row["CreationDate"] < solution_dates[solution]:
            threads[branch].append((row["CreationDate"], int(row["Id"]), row.get("UserId"),
                                    plain(row["Text"])))
    alternatives = defaultdict(list)
    for branch, comments in threads.items():
        parent = parents[branch]
        owner, solution, _ = questions[parent]
        menu = comment_pairs(comments, owner)
        if len(menu) >= 2:
            alternatives[parent].append({"id": parent, "branch": branch, "solution": solution, "menu": menu})
    return alternatives


def restore_context(menus: dict, path: Path) -> list[dict]:
    required = defaultdict(dict)
    for group in menus.values():
        for case in group:
            cutoff = case["menu"][0]["date"]
            required[case["id"]][cutoff] = {}
            if case["branch"] != case["id"]:
                required[case["branch"]][cutoff] = {}
    changes = {"1": "title", "4": "title", "7": "title", "2": "body", "5": "body", "8": "body"}
    for row in xml_rows(path):
        post = int(row["PostId"])
        key = changes.get(row["PostHistoryTypeId"])
        if post not in required or not key or "Text" not in row:
            continue
        ts = row["CreationDate"], int(row["Id"])
        for cutoff, fields in required[post].items():
            if ts[0] < cutoff and (key not in fields or ts > fields[key][0]):
                fields[key] = (ts, plain(row["Text"]))
    restored = []
    for parent, items in menus.items():
        for case in sorted(items, key=lambda x: (x["menu"][0]["date"], x["branch"])):
            cutoff = case["menu"][0]["date"]
            origin = required[parent][cutoff]
            if not {"title", "body"} <= origin.keys():
                continue
            title = origin["title"][1]
            group = " ".join(keywords(title))
            if not group:
                continue
            branch_body = ""
            if case["branch"] != parent:
                earlier = required[case["branch"]][cutoff]
                if "body" not in earlier:
                    continue
                branch_body = earlier["body"][1]
            case["query"] = " ".join((title, origin["body"][1], branch_body))
            case["group"] = group
            case["fold"] = hash_int(f"forum-replies-v1/{group}") % 5
            restored.append(case)
            break
    return restored


def prepare(site: str, archive: Path, source: Path, cache: Path) -> None:
    if digest(archive) != ARCHIVES[site]:
        raise ValueError(f"{site}: archive differs from the pinned release")
    cache.mkdir()
    paths = {name: source / name for name in ("Posts.xml", "Comments.xml", "PostHistory.xml")}
    with closing(sqlite3.connect(cache / "answers.sqlite")) as db, db:
        questions, branches, dates = make_index(db, paths["Posts.xml"])
    print(site, "indexed", len(dates), "solutions", flush=True)
    menus = find_menus(questions, branches, dates, paths["Comments.xml"])
    restored = restore_context(menus, paths["PostHistory.xml"])
    marked, other = [], []
    for case in sorted(restored, key=lambda x: hash_int(f"sample/{site}/{x['id']}")):
        if any(p["kind"] != "other" for p in case["menu"]):
            marked.append(case)
        else:
            other.append(case)
    chosen = marked + other[:max(0, 1800 - len(marked))]
    meta = {
        "site": site, "revision": REVISION, "archive_sha256": ARCHIVES[site],
        "xml_sha256": {name: digest(path) for name, path in paths.items()},
        "solutions": len(dates), "threads_before_history_check": len(menus), "restored": len(restored),
        "evaluated": len(chosen), "evaluated_marked": len(marked),
        "threads_in_comments_on_early_answers": sum(c["branch"] != c["id"] for c in chosen),
        "reply_screens": dict(Counter(p["kind"] for c in chosen for p in c["menu"])),
        "folds": dict(sorted(Counter(c["fold"] for c in chosen).items())),
    }
    (cache / "cases.json").write_text(json.dumps(chosen))
    (cache / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


def load_cases(cache: Path) -> tuple[dict, dict]:
    cases, meta = {}, {}
    for site in SITES:
        cases[site] = json.loads((cache / site / "cases.json").read_text())
        meta[site] = json.loads((cache / site / "source.json").read_text())
        if meta[site]["archive_sha256"] != ARCHIVES[site]:
            raise ValueError(f"{site}: wrong archive")
    return cases, meta


def review_selection(cases: dict) -> list[dict]:
    review = []
    for site, menus in cases.items():
        subsamples = defaultdict(list)
        for case in menus:
            for pair in case["menu"]:
                screen = pair["kind"]
                question = URL.sub(" ", pair["question"])
                if screen != "other":
                    subset = screen
                elif question.count("?") >= 2 or EXTRA_QUESTIONS.search(question):
                    subset = "compound"
                else:
                    continue
                subsamples[subset].append({"site": site, "post": case["id"], "comment": pair["comment"],
                                           "stratum": subset, "question": pair["question"], "reply": pair["reply"]})
        for subset, rows in subsamples.items():
            limit = {"short_unknown": len(rows), "uncertainty": 40, "compound": 60}[subset]
            review.extend(sorted(rows, key=lambda r: hash_int(f"review/{site}/{r['comment']}"))[:limit])
    return review


def score_batch(task: tuple) -> list[dict]:
    site, index, cases = task
    inputs = []
    for case in cases:
        menu = [{**pair, "reply": pair["search_text"], "kind": classify_reply(pair["search_text"])[0]}
                for pair in case["menu"]]
        inputs.append({**case, "menu": menu})
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        results = measure(db, inputs, site)
    for case, row in zip(cases, results, strict=True):
        row["site"] = site
        row["fold"] = case["fold"]
        row["menu"] = case["menu"]
    return results


def measure_all(cache: Path, cases: dict, workers: int) -> list[dict]:
    tasks = [(site, cache / site / "answers.sqlite", group[i:i+48])
             for site, group in cases.items() for i in range(0, len(group), 48)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [row for batch in pool.map(score_batch, tasks) for row in batch]


def measure_site(cache: Path, site: str, workers: int) -> None:
    directory = cache / site
    cases = json.loads((directory / "cases.json").read_text())
    rows = measure_all(cache, {site: cases}, workers)
    entries = [{"id": row["id"], "query_only": row["query_only"],
                "before": row["before"].tolist(), "after": row["after"].tolist(),
                "inputs": {method: x.tolist() for method, x in row["inputs"].items()}}
               for row in rows]
    with gzip.open(directory / "measurements.json.gz", "xt") as stream:
        json.dump({"case_sha256": digest(directory / "cases.json"), "rows": entries}, stream)


def read_measurements(cache: Path, cases: dict) -> list[dict]:
    measurements = []
    for site, menus in cases.items():
        directory = cache / site
        with gzip.open(directory / "measurements.json.gz", "rt") as stream:
            data = json.load(stream)
        if data["case_sha256"] != digest(directory / "cases.json"):
            raise ValueError(f"{site}: cached measurements use different cases")
        for case, row in zip(menus, data["rows"], strict=True):
            if row["id"] != case["id"]:
                raise ValueError(f"{site}: cached measurements have different IDs")
            measurements.append({
                **row, "site": site, "group": case["group"], "fold": case["fold"], "menu": case["menu"],
                "before": np.array(row["before"]), "after": np.array(row["after"]),
                "inputs": {method: np.array(x) for method, x in row["inputs"].items()},
            })
    return measurements


def cross_validation(measurements: list[dict]) -> tuple[list[dict], list[dict], dict]:
    posts, replies, weights = [], [], {}
    for fold in range(5):
        train = [row for row in measurements if row["fold"] != fold]
        test = [row for row in measurements if row["fold"] == fold]
        models = train_models(train)
        weights[str(fold)] = {m: {"weights": w.tolist(), "scale": s.tolist()} for m, (w, s) in models.items()}
        post_rows, pair_rows = test_rows(test, models)
        for source, row in zip(post_rows, test, strict=True):
            assert source["post"] == row["id"]
            posts.append({"site": row["site"], "fold": fold, **source})
        offset = 0
        for row in test:
            count = len(row["menu"])
            tagged = pair_rows[offset:offset+count]
            replies.extend({"site": row["site"], **pair} for pair in tagged)
            offset += count
        assert offset == len(pair_rows)
    return posts, replies, weights


def run_score(cache: Path, output: Path, workers: int, verify: bool, use_cache: bool) -> None:
    if output.exists() and not verify:
        raise FileExistsError(output)
    cases, meta = load_cases(cache)
    measurements = read_measurements(cache, cases) if use_cache else measure_all(cache, cases, workers)
    posts, replies, weights = cross_validation(measurements)
    summary = {"sources": meta, "all": model_summary(posts),
               "sites": {site: model_summary([r for r in posts if r["site"] == site]) for site in SITES},
               "fits": weights}
    groups = {}
    for row in posts:
        row["group"] = groups.setdefault(row["group"], len(groups))
        del row["has_unknown"], row["has_uncertain_text"]
    files = {"summary.json": (json.dumps(summary, indent=2) + "\n").encode(),
             "posts.csv.gz": csv_gzip(posts), "replies.csv.gz": csv_gzip(replies)}
    if verify:
        for name, data in files.items():
            saved = (output / name).read_bytes()
            if name.endswith(".gz"):
                saved, data = gzip.decompress(saved), gzip.decompress(data)
            if saved != data:
                raise ValueError(f"{name} differs from stored results")
    else:
        output.mkdir()
        for name, data in files.items():
            (output / name).write_bytes(data)


def review_summary(cache: Path, output: Path) -> dict:
    cases, _ = load_cases(cache)
    sample = {(r["site"], str(r["comment"])): r for r in review_selection(cases)}
    expected = {key: (str(row["post"]), row["stratum"]) for key, row in sample.items()}
    with (output / "review.csv").open(newline="") as stream:
        labels = list(csv.DictReader(stream))
    if len(labels) != len(expected) or {(r["site"], r["comment"]): (r["post"], r["stratum"])
                                        for r in labels} != expected:
        raise ValueError("The reviewed IDs differ from the frozen sample")
    outcomes = {(r["site"], r["comment"]): r for r in read_gzip(output / "replies.csv.gz")}
    posts = [{k: v if k == "site" else float(v) for k, v in r.items()}
             for r in read_gzip(output / "posts.csv.gz")]

    def summarize(subset: list[dict]) -> dict:
        if not subset:
            return {"replies": 0}
        chosen = [outcomes[r["site"], r["comment"]] for r in subset]
        menus = {(r["site"], int(r["post"])) for r in subset}
        return {
            "by_site": dict(Counter(r["site"] for r in subset)),
            "retrieval_with_fixed_question": mean_change([(r["without_reply"], r["with_reply"]) for r in chosen]),
            "question_selection": model_summary([r for r in posts if (r["site"], r["post"]) in menus]),
        }

    results = {kind: summarize([r for r in labels if r["label"] == kind])
               for kind in sorted({r["label"] for r in labels})}
    bare = []
    for row in labels:
        if row["label"] == "unknown":
            reply = sample[row["site"], row["comment"]]["reply"]
            remainder = UNCERTAIN.sub(" ", MENTION.sub(" ", reply))
            remainder = re.sub(r"\bgood question\b|:[psd]\b", " ", remainder, flags=re.IGNORECASE)
            if not set(re.findall(r"[a-z0-9]+", remainder.lower())) - FILLER:
                bare.append(row)
    return {"reviewed": len(labels), "by_stratum": dict(Counter(r["stratum"] for r in labels)),
            "by_label": results, "bare_unknown": summarize(bare)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("site", choices=SITES)
    prep.add_argument("archive", type=Path)
    prep.add_argument("source", type=Path)
    prep.add_argument("destination", type=Path)
    sample = sub.add_parser("sample")
    sample.add_argument("cache", type=Path)
    extract = sub.add_parser("measure")
    extract.add_argument("cache", type=Path)
    extract.add_argument("site", choices=SITES)
    extract.add_argument("--workers", type=int, default=4)
    rank = sub.add_parser("score")
    rank.add_argument("cache", type=Path)
    rank.add_argument("--workers", type=int, default=4)
    rank.add_argument("--output", type=Path, default=OUTPUT)
    rank.add_argument("--verify", action="store_true")
    rank.add_argument("--use-cache", action="store_true")
    check = sub.add_parser("review")
    check.add_argument("cache", type=Path)
    check.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.site, args.archive, args.source, args.destination)
    elif args.action == "sample":
        selected, _ = load_cases(args.cache)
        print(json.dumps(review_selection(selected), indent=2))
    elif args.action == "measure":
        measure_site(args.cache, args.site, args.workers)
    elif args.action == "score":
        run_score(args.cache, args.output, args.workers, args.verify, args.use_cache)
    else:
        print(json.dumps(review_summary(args.cache, args.output), indent=2))
