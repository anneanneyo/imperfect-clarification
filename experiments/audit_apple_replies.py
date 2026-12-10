"""Reconstruct the 21 previously observed changes of the best question."""
from argparse import ArgumentParser
from contextlib import closing
import csv
import io
import json
from pathlib import Path
import sqlite3

import numpy as np

from askubuntu_replies import ROOT, classify_reply, words
from forum_replies import read_measurements
from forum_transfer import APPLE
from preliminary_retrieval import search
from same_corpus_retrieval import ndcg, winners

OUTPUT = ROOT / "results/reply_effect/apple_switches.csv"


def rank(ranking: list[tuple], solution: int) -> int:
    return next((i for i, (pid, _) in enumerate(ranking, start=1) if pid == solution), 0)


def trace(db: sqlite3.Connection, case: dict, index: int) -> dict:
    pair = case["menu"][index]
    query = list(dict.fromkeys([*words(case["query"], 20), *words(pair["question"], 10)]))
    _, cleaned = classify_reply(pair["search_text"])
    added = [term for term in words(cleaned, 10) if term not in query]
    goal = {case["solution"]}
    first = search(db, query)
    last = search(db, query + added)
    with_reply = ndcg(last, goal)
    leave_out = {
        term: with_reply - ndcg(search(db, query + [other for other in added if other != term]), goal)
        for term in added
    }
    return {
        "comment": pair["comment"], "rank_before": rank(first, case["solution"]),
        "rank_after": rank(last, case["solution"]), "before": ndcg(first, goal), "after": with_reply,
        "added_terms": len(added), "term_effects": leave_out,
    }


def switches(cache: Path) -> list[tuple]:
    directory = cache / APPLE
    cases = json.loads((directory / "cases.json").read_text())
    measurements = read_measurements(cache, {APPLE: cases})
    result = []
    with closing(sqlite3.connect((directory / "answers.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for case, measured in sorted(zip(cases, measurements, strict=True), key=lambda p: p[0]["id"]):
            old_winners, new_winners = winners(measured["before"]), winners(measured["after"])
            if (old_winners & new_winners).any():
                continue
            indices = [int(np.flatnonzero(mask)[0]) for mask in (old_winners, new_winners)]
            old, new = (trace(db, case, i) for i in indices)
            for i, found in zip(indices, (old, new), strict=True):
                if found["before"] != measured["before"][i] or found["after"] != measured["after"][i]:
                    raise ValueError(f"{case['id']}: trace differs from the frozen ranking")
            loses = old["after"] < old["before"]
            gains = new["after"] > new["before"]
            mechanism = {(True, False): "old_fell", (False, True): "new_rose", (True, True): "both"}[loses, gains]
            row = {
                "post": case["id"], "questions": len(old_winners),
                "best_before_count": int(old_winners.sum()), "best_after_count": int(new_winners.sum()),
                "mechanism": mechanism,
                "regret_after_reply": float(measured["after"].max()
                                            - measured["after"][old_winners].mean()),
            }
            for role, detail in (("old", old), ("new", new)):
                for column in ("comment", "rank_before", "rank_after", "added_terms"):
                    row[f"{role}_{column}"] = detail[column]
                changes = detail["term_effects"].values()
                row[f"{role}_most_helpful_term_effect"] = max(changes, default=0.0)
                row[f"{role}_most_harmful_term_effect"] = min(changes, default=0.0)
            result.append((row, case, indices, (old, new)))
    if len(result) != 21:
        raise ValueError("The audit does not match the previously reported 21 branches")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    rows = [row for row, *_ in switches(args.cache)]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    csv_text = stream.getvalue()
    if args.verify:
        if args.output.read_text() != csv_text:
            raise ValueError("The Apple audit differs from the stored result")
    else:
        with args.output.open("x") as file:
            file.write(csv_text)
