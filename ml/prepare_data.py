"""Export the small numeric input to ML.ipynb from the pinned search archives."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from clariq_model import dataset as clariq_dataset
from qulac_first_question import features
from qulac_reply_availability import pairs

QULAC_HASHES = {
    "qulac.json": "da3c775efcb88e0cb48a530445812ee2a896d36b443459c7847cfdcef8024838",
    "eval.tgz": "f32a7aaa19c8fbd4a4157c8661b8e90b1a1678eb7bf62d48256ba40947a4488f",
}
CLARIQ_HASHES = {
    "train.tsv": "65d3da13b2d6ea77e7eaa45290894ffc162a5bd000e7640decd1b0a272a6e9d1",
    "dev.tsv": "68d2a5f87eab73721979b5f45f64099a9b2f080db1d0ce4b979d9daa4249906e",
    "single_turn_train_eval.pkl": "afb354194e7a16e09990f9c535a2a9a0c650e7ff79bf8ab0c305f81f0e59bebf",
}


def check_inputs(folder: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        with (folder / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"{name}: source SHA-256 differs from the pinned version")


def extra_features(query: str, question: str) -> list[float]:
    query_words = re.findall(r"[a-z]+", query.lower())
    words = re.findall(r"[a-z]+", question.lower())
    query_bigrams = set(zip(query_words, query_words[1:]))
    question_bigrams = set(zip(words, words[1:]))
    query_set, question_set = set(query_words), set(words)
    return [
        len(query_set & question_set) / max(1, len(query_set | question_set)),
        len(query_bigrams & question_bigrams) / max(1, len(query_bigrams | question_bigrams)),
        sum(map(len, words)) / max(1, len(words)) / 10,
        1 - len(question_set) / max(1, len(words)) if words else 0,
        float(bool({"no", "not", "never", "without"} & question_set)),
    ]


def export(cache: Path, source: Path, output: Path) -> None:
    check_inputs(cache, QULAC_HASHES)
    check_inputs(source, CLARIQ_HASHES)
    search_outcomes = pairs(cache, source)
    clariq_menus, _ = clariq_dataset(cache, source)
    menus = {
        "qulac": json.loads((cache / "qulac_public_menus_v1.json").read_text()),
        "clariq": clariq_menus,
    }

    datasets, topics, questions, inputs, targets = [], [], [], [], []
    for name, group in menus.items():
        for menu in group:
            topic, query = menu["topic"], menu["query"]
            for question_id, question in menu["questions"]:
                datasets.append(name)
                topics.append(topic)
                questions.append(question_id)
                inputs.append(features(query, question)[1:] + extra_features(query, question))
                targets.append(search_outcomes[name][topic][question_id])

    np.savez_compressed(
        output,
        dataset=np.asarray(datasets),
        topic=np.asarray(topics, dtype=np.int32),
        question=np.asarray(questions, dtype=np.int32),
        features=np.asarray(inputs, dtype=np.float64),
        quality=np.asarray(targets, dtype=np.float64),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qulac_cache", type=Path)
    parser.add_argument("clariq_data", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    export(options.qulac_cache, options.clariq_data, options.output)
