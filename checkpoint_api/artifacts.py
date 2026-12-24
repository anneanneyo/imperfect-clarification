import csv
import gzip
from math import fsum
from pathlib import Path
from statistics import fmean
from typing import Annotated

from pydantic import BaseModel, Field, FiniteFloat

from .schemas import (
    FEATURE_COUNT,
    CandidateScore,
    Dataset,
    ExperimentParameters,
    ExperimentSummary,
    ForwardRequest,
    ForwardResponse,
    MetricName,
    MetricValue,
    ModelInfo,
    ReplayScope,
    RidgeModel,
)

ABLATION_ID = "document-feature-ablation"
ABLATION = "document_feature_ablation"
WEIGHTS = "semantic_replies/summary.json"
RANK = "pre_reply_quality"
QUESTION_STARTS = "are is do does did would could can what which how where when who why".split()

FEATURES = [
    "question_word_count_div_10",
    "post_unique_word_count_div_5",
    "question_overlap_fraction_of_post",
    "question_overlap_fraction_of_question",
    "contains_or",
    *(f"starts_with_{word}" for word in QUESTION_STARTS),
    "bm25_best_score_log1p",
    "bm25_mean_score_log1p",
    "bm25_score_sd_log1p",
    "bm25_score_gap_log1p",
    "bm25_top10_coverage",
    "bm25_top10_overlap_with_post_search",
]
MODEL_TARGETS: dict[RidgeModel, str] = {
    "ridge_bm25": "Относительная оценка NDCG@10 после записанной реплики",
    "ridge_before": "Относительная оценка NDCG@10 до реплики",
}
REPLAY_MODELS = ("legacy", "ridge_before", "ridge_after", "rank_probability")
REPLAY_COLUMNS: dict[MetricName, str] = {
    "ndcg_at_10_before": "before",
    "ndcg_at_10_after": "after",
    "mse_before": "mse",
}

Vector = Annotated[list[FiniteFloat], Field(min_length=FEATURE_COUNT, max_length=FEATURE_COUNT)]
Scale = Annotated[
    list[Annotated[FiniteFloat, Field(gt=0)]],
    Field(min_length=FEATURE_COUNT, max_length=FEATURE_COUNT),
]


class RidgeWeights(BaseModel):
    direct: Vector
    before: Vector
    scale: Scale


class StoredRidge(BaseModel):
    model: RidgeWeights


class StoredSource(BaseModel):
    revision: str


class StoredQuality(BaseModel):
    before: dict[str, FiniteFloat]
    after: dict[str, FiniteFloat]
    mse: dict[str, FiniteFloat] = Field(default_factory=dict)


class StoredSlice(BaseModel):
    posts: Annotated[int, Field(gt=0)]
    quality: StoredQuality
    forecast_mse: dict[str, FiniteFloat] = Field(default_factory=dict)


class StoredEvaluation(BaseModel):
    sources: dict[str, StoredSource]
    by_site: dict[str, StoredSlice]

    def dataset(self, dataset_id: str) -> Dataset:
        versions = {source.revision for source in self.sources.values()}
        if len(versions) != 1 or self.sources.keys() != self.by_site.keys():
            raise ValueError("Inconsistent dataset metadata")
        return Dataset(id=dataset_id, version=versions.pop(), communities=sorted(self.sources))


class StoredRankEvaluation(StoredEvaluation):
    all: StoredSlice
    training_posts: int


class StoredAblation(StoredEvaluation):
    selected: StoredSlice
    selection_groups: list[str]


class StoredAblationDevelopment(BaseModel):
    training_posts: int
    selection_groups: list[str]


class ArchiveEntry(BaseModel):
    summary: ExperimentSummary
    metrics: list[MetricValue]


def stored_metrics(result: StoredSlice, scope: str) -> list[MetricValue]:
    tables: dict[MetricName, dict[str, float]] = {
        "ndcg_at_10_before": result.quality.before,
        "ndcg_at_10_after": result.quality.after,
        "mse_before": result.quality.mse or result.forecast_mse,
    }
    return [
        MetricValue(model=model, scope=scope, metric=name, value=value, threads=result.posts)
        for name, table in tables.items()
        for model, value in sorted(table.items())
    ]


def archive_entries(results: Path) -> list[ArchiveEntry]:
    rank_file = f"{RANK}/summary.json"
    ablation_file = f"{ABLATION}/summary.json"
    rank = StoredRankEvaluation.model_validate_json((results / rank_file).read_bytes())
    ablation = StoredAblation.model_validate_json((results / ablation_file).read_bytes())
    development = StoredAblationDevelopment.model_validate_json(
        (results / ABLATION / "development.json").read_bytes()
    )
    if development.selection_groups != ablation.selection_groups:
        raise ValueError("The test and development feature groups differ")
    return [
        ArchiveEntry(
            summary=ExperimentSummary(
                id="pre-reply-quality",
                title="Прогноз выдачи до ответа",
                dataset=rank.dataset("blender-tex"),
                origin="archived",
                created_at=None,
                parameters=ExperimentParameters(
                    training_threads=rank.training_posts,
                    evaluation_scope="all",
                    document_feature_groups=[
                        "bm25_rank",
                        "original_results",
                        "document_content",
                        "new_question_words",
                    ],
                ),
                source=f"results/{rank_file}",
                report="research/PRE_REPLY_QUALITY.md",
            ),
            metrics=stored_metrics(rank.all, "all")
            + [
                metric
                for site, part in rank.by_site.items()
                for metric in stored_metrics(part, site)
            ],
        ),
        ArchiveEntry(
            summary=ExperimentSummary(
                id=ABLATION_ID,
                title="Сравнение моделей на одинаковых признаках",
                dataset=ablation.dataset("electronics-home-improvement"),
                origin="archived",
                created_at=None,
                parameters=ExperimentParameters(
                    training_threads=development.training_posts,
                    evaluation_scope="all",
                    document_feature_groups=ablation.selection_groups,
                ),
                source=f"results/{ablation_file}",
                report="research/DOCUMENT_FEATURES.md",
            ),
            metrics=stored_metrics(ablation.selected, "all")
            + [
                metric
                for site, part in ablation.by_site.items()
                for metric in stored_metrics(part, site)
            ],
        ),
    ]


def replay_metrics(results: Path, scope: ReplayScope) -> list[MetricValue]:
    with gzip.open(results / ABLATION / "posts.csv.gz", "rt", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    scopes = (
        (scope,)
        if scope != "all"
        else ("all", "electronics.stackexchange.com", "diy.stackexchange.com")
    )
    metrics = []
    for selected_scope in scopes:
        subset = [row for row in rows if selected_scope == "all" or row["site"] == selected_scope]
        for model in REPLAY_MODELS:
            for name, column in REPLAY_COLUMNS.items():
                value = fmean(float(row[f"{model}_{column}"]) for row in subset)
                metrics.append(
                    MetricValue(
                        model=model,
                        scope=selected_scope,
                        metric=name,
                        value=value,
                        threads=len(subset),
                    )
                )
    return metrics


def describe_models() -> list[ModelInfo]:
    return [
        ModelInfo(id=model, target=target, features=FEATURES, weights_source=f"results/{WEIGHTS}")
        for model, target in MODEL_TARGETS.items()
    ]


def predict(model: RidgeWeights, request: ForwardRequest) -> ForwardResponse:
    means = [fmean(c.features[i] for c in request.candidates) for i in range(FEATURE_COUNT)]
    weights = model.direct if request.model == "ridge_bm25" else model.before
    scores = [
        CandidateScore(
            id=candidate.id,
            score=fsum(
                (x - mean) / scale * weight
                for x, mean, scale, weight in zip(
                    candidate.features, means, model.scale, weights, strict=True
                )
            ),
        )
        for candidate in request.candidates
    ]
    best = max(item.score for item in scores)
    return ForwardResponse(
        model=request.model,
        scores=scores,
        best_candidate_ids=[item.id for item in scores if item.score >= best - 1e-12],
    )
