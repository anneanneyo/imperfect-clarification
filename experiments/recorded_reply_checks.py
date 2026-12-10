"""Summarize reviewed partial forum replies and a separate Qulac replay control."""
from argparse import ArgumentParser
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re
import tarfile

import numpy as np

from askubuntu_replies import OUTPUT, classify_reply, hash_int, model_summary
from ml.prepare_data import QULAC_HASHES, check_inputs
from qulac_first_question import DataReader


def read_gzip(path: Path) -> list[dict]:
    with gzip.open(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def mean_change(pairs: list[tuple]) -> dict:
    before, after = np.array(pairs, dtype=float).T
    change = after - before
    return {
        "pairs": len(pairs),
        "without_reply": float(before.mean()),
        "with_reply": float(after.mean()),
        "delta": float(change.mean()),
        "better": int((change > 1e-12).sum()),
        "equal": int((abs(change) <= 1e-12).sum()),
        "worse": int((change < -1e-12).sum()),
    }


def askubuntu(cache: Path, folder: Path) -> dict:
    test = json.loads((cache / "cases.json").read_text())["test"]
    pairs = [(c["id"], p) for c in test for p in c["menu"]]
    uncertain = [(pid, p) for pid, p in pairs if p["kind"] == "uncertain_with_text"]
    multiple = [(pid, p) for pid, p in pairs if p["kind"] == "other" and p["question"].count("?") >= 2]
    multiple.sort(key=lambda t: hash_int(f"partial-review-v1/{t[1]['comment']}"))
    expected = {(str(pid), str(p["comment"])): kind for menu, kind in
                [(uncertain, "uncertainty"), (multiple[:24], "multiple_questions")] for pid, p in menu}
    with (folder / "partial_review.csv").open(newline="") as stream:
        review = list(csv.DictReader(stream))
    if {(r["post"], r["comment"]): r["stratum"] for r in review} != expected or len(review) != len(expected):
        raise ValueError("The annotated replies do not match the fixed review sample")
    scores = {(r["post"], r["comment"]): r for r in read_gzip(folder / "replies.csv.gz")}
    outcomes = {}
    for label in sorted({r["label"] for r in review}):
        sample = [scores[r["post"], r["comment"]] for r in review if r["label"] == label]
        outcomes[label] = mean_change([(r["without_reply"], r["with_reply"]) for r in sample])
    partial_posts = {r["post"] for r in review if r["label"] == "partial"}
    post_rows = [{k: float(v) for k, v in r.items()} for r in read_gzip(folder / "posts.csv.gz")
                 if r["post"] in partial_posts]
    return {
        "reviewed": len(review),
        "reviewed_by_stratum": dict(Counter(r["stratum"] for r in review)),
        "reply_effect_by_review_label": outcomes,
        "ranker_delta_on_posts_with_reviewed_partial_reply": model_summary(post_rows),
    }


def qulac(cache: Path) -> dict:
    check_inputs(cache, QULAC_HASHES)
    raw = json.loads((cache / "qulac.json").read_text())
    menus = json.loads((cache / "qulac_public_menus_v1.json").read_text())
    allowed = {(m["topic"], q) for m in menus for q, _ in m["questions"]}
    with tarfile.open(cache / "eval.tgz") as archive:
        metric = DataReader(archive.extractfile("eval_hist012_dict.pkl")).load()["NDCG10"]
    scored = {"unknown": [], "uncertain_with_text": [], "other": []}
    for i, key in raw["topic_facet_question_id"].items():
        topic, _, question = key.split("-")
        if not question.isdigit() or (int(topic), int(question)) not in allowed:
            continue
        reply = re.sub(r"\bim\b", "i'm", raw["answer"][i].lower())
        kind, _ = classify_reply(reply)
        scored[kind].append((int(topic), metric[key + "-0"], metric[key + "-1"]))
    if sum(map(len, scored.values())) != 9529:
        raise ValueError("The rows do not match the fixed Qulac evaluation menus")
    return {kind: {"topics": len({t for t, _, _ in rows}),
                   **mean_change([(b, a) for _, b, a in rows])}
            for kind, rows in scored.items()}


if __name__ == "__main__":
    default_cache = Path.home() / ".cache/clarification-research"
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUTPUT)
    parser.add_argument("--askubuntu", type=Path, default=default_cache / "human-clarification/askubuntu-v1")
    parser.add_argument("--qulac", type=Path, default=default_cache / "qulac")
    opts = parser.parse_args()
    diagnostics = {"askubuntu_review": askubuntu(opts.askubuntu, opts.results),
                   "qulac_crowdsourced_reply_control": qulac(opts.qulac)}
    print(json.dumps(diagnostics, indent=2))
