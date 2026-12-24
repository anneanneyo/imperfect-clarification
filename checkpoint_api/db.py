import sqlite3
from collections.abc import Iterator
from datetime import datetime
from typing import Annotated, cast

from fastapi import Depends, Request
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, create_engine, event
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .schemas import MetricName, RunOrigin, RunStatus


class Base(DeclarativeBase):
    pass


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    dataset_id: Mapped[str] = mapped_column(String(80))
    dataset_version: Mapped[str] = mapped_column(String(80))
    communities: Mapped[list[str]] = mapped_column(JSON)
    origin: Mapped[RunOrigin] = mapped_column(String(16))
    status: Mapped[RunStatus] = mapped_column(String(16))
    training_threads: Mapped[int] = mapped_column(Integer)
    evaluation_scope: Mapped[str] = mapped_column(String(80))
    document_feature_groups: Mapped[list[str]] = mapped_column(JSON)
    source: Mapped[str] = mapped_column(String(240))
    report: Mapped[str] = mapped_column(String(240))
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Metric(Base):
    __tablename__ = "metrics"

    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True
    )
    model: Mapped[str] = mapped_column(String(80), primary_key=True)
    scope: Mapped[str] = mapped_column(String(80), primary_key=True)
    metric: Mapped[MetricName] = mapped_column(String(32), primary_key=True)
    value: Mapped[float] = mapped_column(Float)
    threads: Mapped[int] = mapped_column(Integer)


class Database:
    def __init__(self, url: URL) -> None:
        if url.get_backend_name() == "sqlite":
            self.engine = create_engine(url, connect_args={"autocommit": False}, pool_pre_ping=True)
            event.listen(self.engine, "connect", self.enable_sqlite_foreign_keys)
        else:
            self.engine = create_engine(url, pool_pre_ping=True)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)

    @staticmethod
    def enable_sqlite_foreign_keys(connection: object, _: object) -> None:
        assert isinstance(connection, sqlite3.Connection)
        previous = connection.autocommit
        connection.autocommit = True
        try:
            connection.execute("PRAGMA foreign_keys=ON")
        finally:
            connection.autocommit = previous


def get_session(request: Request) -> Iterator[Session]:
    db = cast(Database, request.app.state.db)
    with db.sessions() as session:
        yield session


DbSession = Annotated[Session, Depends(get_session)]
