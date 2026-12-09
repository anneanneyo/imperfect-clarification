"""One-question ranking on the fixed search menus used in checkpoint 3."""
from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 23, 37, 51, 79)
FRACTIONS = (10, 25, 50, 100)
BASE_COLUMNS = 20
P_ANSWER = 0.5
DATASETS = ("qulac", "clariq")
AUGMENTATIONS = {
    "mlp": (False, False),
    "mlp_submenu": (True, False),
    "mlp_probability": (False, True),
    "mlp_both": (True, True),
}
MAIN_METHODS = ("uniform", "ridge_answer", "ridge_mixed", "ridge_tuned", "mlp", "oracle")
RIDGE_SETTINGS = [(columns, alpha) for columns in (BASE_COLUMNS, 25) for alpha in (10, 1, 100)]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Menu:
    dataset: str
    topic: int
    questions: tuple[int, ...]
    features: FloatArray
    quality: FloatArray

    def outcome(self, probability: float = P_ANSWER) -> FloatArray:
        without, with_answer = self.quality.T
        return (1 - probability) * without + probability * with_answer


@dataclass(frozen=True)
class Score:
    dataset: str
    topic: int
    method: str
    seed: int
    percent: int
    quality: float
    winners: tuple[int, ...]


def fold(topic: int) -> int:
    digest = hashlib.sha256(f"qulac-v1/{topic}".encode()).hexdigest()
    return int(digest, 16) % 5


def load_menus(path: Path = ROOT / "ml/menus.npz") -> dict[str, list[Menu]]:
    with np.load(path, allow_pickle=False) as data:
        dataset, topic = data["dataset"], data["topic"]
        x, y = data["features"], data["quality"]
        ids = data["question"]
    assert x.shape == (2905, 25) and y.shape == (2905, 2)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert ((0 <= y) & (y <= 1)).all()
    groups = {}
    for name in DATASETS:
        menus = []
        for t in np.unique(topic[dataset == name]):
            in_menu = (dataset == name) & (topic == t)
            questions = tuple(map(int, ids[in_menu]))
            assert len(questions) >= 2 and len(set(questions)) == len(questions)
            menus.append(Menu(name, int(t), questions, x[in_menu], y[in_menu]))
        groups[name] = menus
    assert [len(groups[name]) for name in DATASETS] == [186, 39]
    return groups


def center(values: FloatArray) -> FloatArray:
    return values - values.mean(axis=0)


def fit_ridge(train: list[Menu], columns: int = BASE_COLUMNS, alpha: int = 10) -> FloatArray:
    x = np.concatenate([center(m.features[:, :columns]) for m in train])
    y = np.concatenate([center(m.quality) for m in train])
    return np.linalg.solve(x.T @ x + alpha * np.eye(columns), x.T @ y)


def ridge_scores(menu: Menu, weights: FloatArray, answer_only: bool = False) -> FloatArray:
    pred = center(menu.features[:, :len(weights)]) @ weights
    return pred[:, 1] if answer_only else pred.mean(axis=1)


def evaluate(menu: Menu, predictions: FloatArray, method: str, seed: int = -1,
             percent: int = 100) -> Score:
    assert predictions.shape == (len(menu.questions),)
    assert np.isfinite(predictions).all()
    top = predictions >= predictions.max() - 1e-12
    winners = tuple(q for q, chosen in zip(menu.questions, top, strict=True) if chosen)
    return Score(menu.dataset, menu.topic, method, seed, percent,
                 float(menu.outcome()[top].mean()), winners)


def tune_ridge(train: list[Menu]) -> tuple[int, int]:
    groups = sorted({fold(m.topic) for m in train})
    scores = []
    for columns, alpha in RIDGE_SETTINGS:
        held_out = []
        for group in groups:
            weights = fit_ridge([m for m in train if fold(m.topic) != group], columns, alpha)
            held_out.extend(evaluate(m, ridge_scores(m, weights), "ridge_tuned").quality
                            for m in train if fold(m.topic) == group)
        scores.append(float(np.mean(held_out)))
    # Settings are ordered to break ties in favor of the original features and alpha.
    return RIDGE_SETTINGS[int(np.flatnonzero(np.asarray(scores) >= max(scores) - 1e-12)[0])]


def mlp_inputs(features: FloatArray, probability: float) -> FloatArray:
    return np.column_stack([center(features[:, :BASE_COLUMNS]),
                            np.full(len(features), probability - P_ANSWER)])


def training_rows(train: list[Menu], seed: int, submenus: bool,
                  extra_probabilities: bool) -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(seed)
    probabilities = (P_ANSWER, 0.25, 0.75) if extra_probabilities else (P_ANSWER,)
    x, y = [], []
    for menu in train:
        indices = [np.arange(len(menu.questions))]
        if submenus and len(menu.questions) > 2:
            indices.append(np.sort(rng.choice(len(menu.questions),
                                              (len(menu.questions) + 1) // 2, replace=False)))
        for keep in indices:
            for probability in probabilities:
                x.append(mlp_inputs(menu.features[keep], probability))
                y.append(center(menu.outcome(probability)[keep]))
    return np.concatenate(x), np.concatenate(y)


@dataclass
class MLP:
    network: nn.Sequential
    scale: FloatArray

    def predict(self, menu: Menu) -> FloatArray:
        with torch.inference_mode():
            x = mlp_inputs(menu.features, P_ANSWER) / self.scale
            return self.network(torch.tensor(x, dtype=torch.float32)).flatten().numpy().astype(float)


def fit_mlp(train: list[Menu], seed: int, submenus: bool = False,
            extra_probabilities: bool = False) -> MLP:
    x, y = training_rows(train, seed, submenus, extra_probabilities)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1
    x_tensor = torch.tensor(x / scale, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    torch.manual_seed(seed)
    network = nn.Sequential(
        nn.Linear(x.shape[1], 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1)
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=0.01, weight_decay=0.001)
    for _ in range(160):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(network(x_tensor).flatten(), y_tensor)
        loss.backward()
        optimizer.step()
    network.eval()
    return MLP(network, scale)


def run(groups: dict[str, list[Menu]]) -> tuple[list[Score], list[dict], FloatArray]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    scores, configurations = [], []
    qulac = groups["qulac"]
    for split in range(6):
        external = split == 5
        train = [m for m in qulac if external or fold(m.topic) != split]
        test = groups["clariq"] if external else [m for m in qulac if fold(m.topic) == split]

        ridge = fit_ridge(train)
        columns, alpha = tune_ridge(train)
        tuned = fit_ridge(train, columns, alpha)
        configurations.append({
            "evaluation": "clariq" if external else f"qulac_fold_{split}",
            "train_topics": len(train), "evaluation_topics": len(test),
            "columns": columns, "alpha": alpha,
        })
        for m in test:
            scores.extend([
                evaluate(m, np.zeros(len(m.questions)), "uniform"),
                evaluate(m, m.outcome(), "oracle"),
                evaluate(m, ridge_scores(m, ridge, answer_only=True), "ridge_answer"),
                evaluate(m, ridge_scores(m, ridge), "ridge_mixed"),
                evaluate(m, ridge_scores(m, tuned), "ridge_tuned"),
            ])

        for seed in SEEDS:
            for method, (submenus, probabilities) in AUGMENTATIONS.items():
                model = fit_mlp(train, seed, submenus, probabilities)
                scores.extend(evaluate(m, model.predict(m), method, seed) for m in test)

            # A single permutation gives nested subsets, shared by ridge and MLP.
            rng = np.random.default_rng([seed, split])
            order = rng.permutation(len(train))
            for percent in FRACTIONS[:-1]:
                size = (percent * len(train) + 99) // 100
                subset = [train[i] for i in sorted(order[:size])]
                small_ridge = fit_ridge(subset)
                small_mlp = fit_mlp(subset, seed)
                scores.extend(evaluate(m, ridge_scores(m, small_ridge), "ridge_mixed", seed, percent)
                              for m in test)
                scores.extend(evaluate(m, small_mlp.predict(m), "mlp", seed, percent)
                              for m in test)

    # Last split fits on every Qulac topic; it is the candidate for inference.
    return scores, configurations, ridge


def metric(scores: list[Score], dataset: str, method: str, percent: int = 100) -> dict:
    by_seed: dict[int, list[float]] = {}
    for row in scores:
        if (row.dataset, row.method, row.percent) == (dataset, method, percent):
            by_seed.setdefault(row.seed, []).append(row.quality)
    means = [float(np.mean(by_seed[seed])) for seed in sorted(by_seed)]
    return {"mean": float(np.mean(means)),
            "std": float(np.std(means, ddof=1)) if len(means) > 1 else None,
            "seed_means": means}


def paired_difference(scores: list[Score], dataset: str, method: str, baseline: str) -> dict:
    by_topic: dict[tuple[int, str], list[float]] = {}
    for row in scores:
        if row.dataset == dataset and row.percent == 100 and row.method in (method, baseline):
            by_topic.setdefault((row.topic, row.method), []).append(row.quality)
    topics = sorted({key[0] for key in by_topic})
    differences = np.array([np.mean(by_topic[t, method]) - np.mean(by_topic[t, baseline]) for t in topics])
    rng = np.random.default_rng(20261210)
    samples = rng.choice(differences, (10_000, len(differences))).mean(axis=1)
    return {"mean": float(differences.mean()), "ci95": np.quantile(samples, [.025, .975]).tolist()}


def biggest_errors(scores: list[Score], groups: dict[str, list[Menu]]) -> dict[str, list[dict]]:
    cases = {}
    rows = {(s.dataset, s.topic, s.method, s.seed): s for s in scores if s.percent == 100}
    for dataset, menus in groups.items():
        ranked = []
        for m in menus:
            oracle = rows[dataset, m.topic, "oracle", -1]
            ridge = rows[dataset, m.topic, "ridge_mixed", -1]
            runs = [rows[dataset, m.topic, "mlp", seed] for seed in SEEDS]
            choices = Counter(str(q) for run in runs for q in run.winners)
            mean = float(np.mean([run.quality for run in runs]))
            ranked.append(dict(
                topic=m.topic, candidates=len(m.questions), mlp=mean,
                regret=oracle.quality - mean, best=oracle.quality,
                best_ids=list(oracle.winners), ridge=ridge.quality, ridge_ids=list(ridge.winners),
                mlp_choices=dict(choices),
            ))
        cases[dataset] = sorted(ranked, key=lambda x: (-x["regret"], x["topic"]))[:2]
    return cases


def summarize(scores: list[Score], configs: list[dict], groups: dict[str, list[Menu]]) -> dict:
    return {
        "seeds": SEEDS,
        "answer_probability": P_ANSWER,
        "metrics": {d: {m: metric(scores, d, m) for m in MAIN_METHODS} for d in DATASETS},
        "mlp_vs_ridge": {d: paired_difference(scores, d, "mlp", "ridge_mixed") for d in DATASETS},
        "learning_curve": {
            d: {str(p): {m: metric(scores, d, m, p) for m in ("ridge_mixed", "mlp")}
                for p in FRACTIONS}
            for d in DATASETS
        },
        "augmentations": {d: {m: metric(scores, d, m) for m in AUGMENTATIONS} for d in DATASETS},
        "ridge_settings": configs,
        "biggest_errors": biggest_errors(scores, groups),
    }


def verify_prior_ridge(scores: list[Score]) -> None:
    with (ROOT / "results/search_availability_transfer.csv").open(newline="") as file:
        old = {(r["dataset"], int(r["topic"])): r for r in csv.DictReader(file)}
    columns = {"uniform": "uniform", "ridge_answer": "full", "ridge_mixed": "mixed", "oracle": "best"}
    matches = [s for s in scores if s.method in columns and s.seed == -1 and s.percent == 100]
    assert len(matches) == len(old) * len(columns)
    for s in matches:
        assert abs(s.quality - float(old[s.dataset, s.topic][columns[s.method]])) < 1e-12


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for summary and ridge weights")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    groups = load_menus()
    scores, configs, ridge = run(groups)
    verify_prior_ridge(scores)
    result = summarize(scores, configs, groups)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    np.savez_compressed(args.output / "ridge.npz", weights=ridge, alpha=10,
                        base_columns=BASE_COLUMNS, answer_probability=P_ANSWER)
