from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .artifacts import WEIGHTS, StoredRidge
from .config import Settings
from .db import Database
from .routes import router
from .schemas import ErrorResponse, ValidationIssue, ValidationResponse
from .service import ExperimentNotFound, MetricsNotFound


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()
    weights = StoredRidge.model_validate_json((settings.results_dir / WEIGHTS).read_bytes()).model
    db = Database(settings.sqlalchemy_url())

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            db.engine.dispose()

    app = FastAPI(
        title="Уточняющие вопросы при неполных ответах",
        description="Результаты экспериментов и прогноз ценности уточняющего вопроса.",
        version="0.1.0",
        lifespan=lifespan,
        responses={422: {"model": ValidationResponse, "description": "Ошибка валидации"}},
    )
    app.state.settings = settings
    app.state.db = db
    app.state.weights = weights

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        issues = [
            ValidationIssue(loc=list(item["loc"]), msg=item["msg"], type=item["type"])
            for item in exc.errors()
        ]
        return JSONResponse(status_code=422, content=ValidationResponse(detail=issues).model_dump())

    @app.exception_handler(ExperimentNotFound)
    async def missing_experiment(_: Request, __: ExperimentNotFound) -> JSONResponse:
        error = ErrorResponse(detail="Эксперимент не найден")
        return JSONResponse(status_code=404, content=error.model_dump())

    @app.exception_handler(MetricsNotFound)
    async def missing_metrics(_: Request, __: MetricsNotFound) -> JSONResponse:
        error = ErrorResponse(detail="Для выбранных параметров метрики не найдены")
        return JSONResponse(status_code=404, content=error.model_dump())

    app.include_router(router)
    return app
