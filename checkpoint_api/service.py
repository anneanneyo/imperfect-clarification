from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .artifacts import ABLATION, ABLATION_ID, archive_entries, replay_metrics
from .db import Experiment, Metric
from .schemas import (
    Dataset,
    ExperimentMetrics,
    ExperimentPage,
    ExperimentParameters,
    ExperimentSummary,
    MetricName,
    MetricValue,
    ModelComparison,
    ReplayRequest,
)


class ExperimentNotFound(LookupError):
    pass


class MetricsNotFound(LookupError):
    pass


def as_summary(row: Experiment) -> ExperimentSummary:
    created = row.created_at
    if created is not None and created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    return ExperimentSummary(
        id=row.id,
        title=row.title,
        origin=row.origin,
        status=row.status,
        created_at=created,
        dataset=Dataset(
            id=row.dataset_id, version=row.dataset_version, communities=row.communities
        ),
        parameters=ExperimentParameters(
            training_threads=row.training_threads,
            evaluation_scope=row.evaluation_scope,
            document_feature_groups=row.document_feature_groups,
        ),
        source=row.source,
        report=row.report,
    )


def list_experiments(session: Session, limit: int, offset: int) -> ExperimentPage:
    total = session.scalar(select(func.count()).select_from(Experiment))
    rows = session.scalars(select(Experiment).order_by(Experiment.id).offset(offset).limit(limit))
    return ExperimentPage(
        items=[as_summary(row) for row in rows], total=total or 0, limit=limit, offset=offset
    )


def get_experiment(session: Session, experiment_id: str) -> Experiment:
    row = session.get(Experiment, experiment_id)
    if row is None:
        raise ExperimentNotFound(experiment_id)
    return row


def read_metrics(session: Session, experiment_id: str, scope: str | None) -> ExperimentMetrics:
    experiment = get_experiment(session, experiment_id)
    query = select(Metric).where(Metric.experiment_id == experiment_id)
    if scope is not None:
        query = query.where(Metric.scope == scope)
    rows = session.scalars(query.order_by(Metric.scope, Metric.metric, Metric.model)).all()
    if not rows:
        raise MetricsNotFound(scope)
    return ExperimentMetrics(
        experiment=as_summary(experiment), metrics=[MetricValue.model_validate(r) for r in rows]
    )


def compare_models(
    session: Session, experiment_id: str, scope: str, metric: MetricName, left: str, right: str
) -> ModelComparison:
    get_experiment(session, experiment_id)
    rows = session.scalars(
        select(Metric).where(
            Metric.experiment_id == experiment_id,
            Metric.scope == scope,
            Metric.metric == metric,
            Metric.model.in_([left, right]),
        )
    )
    by_model = {r.model: MetricValue.model_validate(r) for r in rows}
    if left not in by_model or right not in by_model:
        raise MetricsNotFound(scope, metric, left, right)
    return ModelComparison(
        experiment_id=experiment_id,
        scope=scope,
        metric=metric,
        left=by_model[left],
        right=by_model[right],
        right_minus_left=by_model[right].value - by_model[left].value,
    )


def insert_experiment(
    session: Session, summary: ExperimentSummary, metrics: list[MetricValue]
) -> None:
    session.add(
        Experiment(
            id=summary.id,
            title=summary.title,
            dataset_id=summary.dataset.id,
            dataset_version=summary.dataset.version,
            communities=summary.dataset.communities,
            origin=summary.origin,
            status=summary.status,
            training_threads=summary.parameters.training_threads,
            evaluation_scope=summary.parameters.evaluation_scope,
            document_feature_groups=summary.parameters.document_feature_groups,
            source=summary.source,
            report=summary.report,
            created_at=summary.created_at,
        )
    )
    session.flush()
    session.add_all(
        [
            Metric(
                experiment_id=summary.id,
                model=m.model,
                scope=m.scope,
                metric=m.metric,
                value=m.value,
                threads=m.threads,
            )
            for m in metrics
        ]
    )


def seed_archive(session: Session, results: Path) -> None:
    entries = archive_entries(results)
    with session.begin():
        for entry in entries:
            if session.get(Experiment, entry.summary.id) is not None:
                continue
            try:
                with session.begin_nested():
                    insert_experiment(session, entry.summary, entry.metrics)
            except IntegrityError:
                if session.get(Experiment, entry.summary.id) is None:
                    raise


def run_replay(session: Session, results: Path, request: ReplayRequest) -> ExperimentMetrics:
    original = as_summary(get_experiment(session, ABLATION_ID))
    metrics = replay_metrics(results, request.scope)
    dataset = original.dataset
    if request.scope != "all":
        dataset = Dataset(id=dataset.id, version=dataset.version, communities=[request.scope])
    summary = ExperimentSummary(
        id=f"replay-{uuid4().hex}",
        title="Повторный расчёт по сохранённой выдаче",
        dataset=dataset,
        origin="replay",
        created_at=datetime.now(UTC),
        parameters=ExperimentParameters(
            training_threads=original.parameters.training_threads,
            evaluation_scope=request.scope,
            document_feature_groups=original.parameters.document_feature_groups,
        ),
        source=f"results/{ABLATION}/posts.csv.gz",
        report=original.report,
    )
    insert_experiment(session, summary, metrics)
    session.commit()
    return ExperimentMetrics(experiment=summary, metrics=metrics)
