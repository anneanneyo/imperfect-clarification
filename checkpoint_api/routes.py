from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from . import service
from .artifacts import MODEL_TARGETS, RidgeWeights, describe_models, predict
from .auth import AppSettings, issue_token, require_editor
from .db import DbSession, Experiment
from .schemas import (
    ErrorResponse,
    ExperimentMetrics,
    ExperimentPage,
    ForwardRequest,
    ForwardResponse,
    HealthResponse,
    InfoResponse,
    LoginRequest,
    MetricName,
    ModelComparison,
    ModelInfo,
    ReplayRequest,
    Slug,
    TokenResponse,
)

router = APIRouter()


@router.get("/info", tags=["Сервис"], summary="О проекте и доступных моделях")
def info() -> InfoResponse:
    return InfoResponse(
        project="Уточняющие вопросы при неполных ответах",
        description="Сравнение способов выбора уточняющего вопроса по качеству поисковой выдачи.",
        models=list(MODEL_TARGETS),
        replay="Повторный расчёт NDCG@10 и MSE по сохранённой выдаче форума.",
    )


@router.get(
    "/health",
    tags=["Сервис"],
    summary="Готовность базы данных",
    responses={503: {"model": ErrorResponse}},
)
def health(session: DbSession) -> HealthResponse:
    try:
        session.execute(select(Experiment.id).limit(1))
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="База данных недоступна") from exc
    return HealthResponse()


@router.post(
    "/token", tags=["Авторизация"], summary="Выдать JWT", responses={401: {"model": ErrorResponse}}
)
def token(credentials: LoginRequest, settings: AppSettings, response: Response) -> TokenResponse:
    result = issue_token(credentials, settings)
    response.headers["Cache-Control"] = "no-store"
    return result


@router.get("/experiments", tags=["Эксперименты"], summary="Список экспериментов")
def experiments(
    session: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=2_147_483_647)] = 0,
) -> ExperimentPage:
    return service.list_experiments(session, limit, offset)


@router.get(
    "/experiments/{experiment_id}/metrics",
    tags=["Эксперименты"],
    summary="Метрики эксперимента",
    responses={404: {"model": ErrorResponse}},
)
def metrics(
    experiment_id: Annotated[Slug, Path(description="Идентификатор из списка экспериментов")],
    session: DbSession,
    scope: Annotated[Slug | None, Query(description="Все ветки или домен форума")] = None,
) -> ExperimentMetrics:
    return service.read_metrics(session, experiment_id, scope)


@router.post(
    "/experiments",
    status_code=201,
    tags=["Эксперименты"],
    summary="Пересчитать метрики по сохранённой выдаче",
    description="Пересчитывает метрики по сохранённому CSV и записывает новый запуск в БД.",
    dependencies=[Depends(require_editor)],
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
)
def replay(
    payload: ReplayRequest, session: DbSession, settings: AppSettings, response: Response
) -> ExperimentMetrics:
    result = service.run_replay(session, settings.results_dir, payload)
    response.headers["Location"] = f"/experiments/{result.experiment.id}/metrics"
    return result


@router.get("/models", tags=["Модели"], summary="Версии моделей и порядок входных признаков")
def models() -> list[ModelInfo]:
    return describe_models()


@router.get(
    "/models/compare",
    tags=["Модели"],
    summary="Сравнить две модели внутри эксперимента",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def compare(
    session: DbSession,
    experiment_id: Annotated[Slug, Query()],
    left: Annotated[Slug, Query()],
    right: Annotated[Slug, Query()],
    scope: Annotated[Slug, Query()] = "all",
    metric: MetricName = "ndcg_at_10_after",
) -> ModelComparison:
    if left == right:
        raise HTTPException(status_code=400, detail="Выберите две разные модели")
    return service.compare_models(session, experiment_id, scope, metric, left, right)


@router.post("/forward", tags=["Модели"], summary="Оценить уточняющие вопросы")
def forward(payload: ForwardRequest, request: Request) -> ForwardResponse:
    weights = cast(RidgeWeights, request.app.state.weights)
    return predict(weights, payload)
