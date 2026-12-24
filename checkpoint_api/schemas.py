from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, SecretStr, model_validator

FEATURE_COUNT = 26

RunOrigin = Literal["archived", "replay"]
RunStatus = Literal["completed"]
MetricName = Literal["ndcg_at_10_before", "ndcg_at_10_after", "mse_before"]
RidgeModel = Literal["ridge_bm25", "ridge_before"]
ReplayScope = Literal["all", "electronics.stackexchange.com", "diy.stackexchange.com"]
Slug = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[a-z0-9][a-z0-9_.-]*$")]
FeatureValue = Annotated[FiniteFloat, Field(ge=-1_000_000, le=1_000_000)]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorResponse(BaseModel):
    detail: str


class ValidationIssue(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class ValidationResponse(BaseModel):
    detail: list[ValidationIssue]


class InfoResponse(BaseModel):
    project: str
    description: str
    models: list[RidgeModel]
    replay: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    database: Literal["ready"] = "ready"


class LoginRequest(RequestModel):
    username: Annotated[str, Field(min_length=1, max_length=64)]
    password: Annotated[SecretStr, Field(min_length=1, max_length=512)]


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class Dataset(BaseModel):
    id: str
    version: str
    communities: list[str]


class ExperimentParameters(BaseModel):
    training_threads: int
    evaluation_scope: str
    document_feature_groups: list[str]


class ExperimentSummary(BaseModel):
    id: str
    title: str
    dataset: Dataset
    status: RunStatus = "completed"
    origin: RunOrigin
    parameters: ExperimentParameters
    source: str
    report: str
    created_at: datetime | None


class ExperimentPage(BaseModel):
    items: list[ExperimentSummary]
    total: int
    offset: int
    limit: int


class MetricValue(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model: str
    scope: str
    metric: MetricName
    value: FiniteFloat
    threads: Annotated[int, Field(gt=0)]


class ExperimentMetrics(BaseModel):
    experiment: ExperimentSummary
    metrics: list[MetricValue]


class ModelComparison(BaseModel):
    experiment_id: str
    scope: str
    metric: MetricName
    left: MetricValue
    right: MetricValue
    right_minus_left: float


class ReplayRequest(RequestModel):
    scope: ReplayScope = "all"


class Candidate(RequestModel):
    id: Slug
    features: Annotated[
        list[FeatureValue],
        Field(
            min_length=FEATURE_COUNT,
            max_length=FEATURE_COUNT,
            description="26 признаков в порядке из GET /models. Передайте все вопросы одной ветки.",
        ),
    ]


class ForwardRequest(RequestModel):
    model: RidgeModel = "ridge_bm25"
    candidates: Annotated[list[Candidate], Field(min_length=1, max_length=64)]

    @model_validator(mode="after")
    def unique_candidates(self) -> Self:
        if len({item.id for item in self.candidates}) != len(self.candidates):
            raise ValueError("Идентификаторы вопросов должны различаться")
        return self


class CandidateScore(BaseModel):
    id: str
    score: float


class ForwardResponse(BaseModel):
    model: RidgeModel
    scores: list[CandidateScore]
    best_candidate_ids: list[str]


class ModelInfo(BaseModel):
    id: RidgeModel
    target: str
    features: list[str]
    weights_source: str
