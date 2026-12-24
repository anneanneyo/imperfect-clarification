import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import func, select

from checkpoint_api.auth import ALGORITHM, AUDIENCE, ISSUER, WRITE_SCOPE
from checkpoint_api.config import Settings
from checkpoint_api.db import Database, Experiment
from checkpoint_api.main import create_app
from checkpoint_api.service import seed_archive

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_ID = "document-feature-ablation"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        api_username="test-editor",
        api_password=SecretStr("test-password-only"),
        jwt_secret=SecretStr("isolated-test-signing-key-with-32-characters"),
        database_url=SecretStr(f"sqlite:///{tmp_path / 'service.sqlite3'}"),
        results_dir=ROOT / "results",
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    alembic = Config(str(ROOT / "alembic.ini"))
    alembic.attributes["database_url"] = settings.sqlalchemy_url()
    command.upgrade(alembic, "head")
    command.check(alembic)
    db = Database(settings.sqlalchemy_url())
    with db.sessions() as session:
        seed_archive(session, settings.results_dir)
        seed_archive(session, settings.results_dir)
        assert session.scalar(select(func.count()).select_from(Experiment)) == 2
    db.engine.dispose()
    with TestClient(create_app(settings)) as client:
        yield client


def editor_token(client: TestClient, settings: Settings) -> str:
    response = client.post(
        "/token",
        json={
            "username": settings.api_username,
            "password": settings.api_password.get_secret_value(),
        },
    )
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    payload = response.json()
    assert payload["token_type"] == "bearer"
    assert payload["expires_in"] == settings.token_ttl_minutes * 60
    return str(payload["access_token"])


def test_info_health_and_openapi(client: TestClient) -> None:
    info = client.get("/info")
    assert info.status_code == 200
    assert info.json()["models"] == ["ridge_bm25", "ridge_before"]
    assert client.get("/health").json() == {"status": "ok", "database": "ready"}
    assert client.get("/docs").status_code == 200
    openapi = client.get("/openapi.json").json()
    assert openapi["paths"]["/experiments"]["post"]["security"] == [{"JWT": []}]
    assert openapi["components"]["securitySchemes"]["JWT"]["bearerFormat"] == "JWT"
    assert "201" in openapi["paths"]["/experiments"]["post"]["responses"]
    assert openapi["paths"]["/forward"]["post"]["responses"]["422"]["content"]["application/json"]


def test_health_requires_database_schema(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 503


def test_invalid_input_returns_422_without_reflecting_input(client: TestClient) -> None:
    response = client.post(
        "/forward",
        json={
            "model": "ridge_bm25",
            "candidates": [{"id": "q1", "features": [0.0]}],
        },
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "candidates", 0, "features"]
    assert "input" not in response.json()["detail"][0]
    assert client.get("/experiments?limit=0").status_code == 422
    assert client.post("/experiments", json={"scope": "unknown"}).status_code == 401


def test_token_and_replay_authentication(client: TestClient, settings: Settings) -> None:
    assert client.post("/token", json={"username": "anna", "password": "wrong"}).status_code == 401
    for token in ("", "invalid-jwt"):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        response = client.post("/experiments", json={"scope": "all"}, headers=headers)
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"

    now = datetime.now(UTC)
    claims = {
        "sub": settings.api_username,
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": now - timedelta(minutes=10),
        "exp": now + timedelta(minutes=5),
    }
    for extra, expected in (
        ({"scope": "experiments:read"}, 403),
        ({"scope": WRITE_SCOPE, "exp": now - timedelta(minutes=5)}, 401),
    ):
        token = jwt.encode(
            {**claims, **extra}, settings.jwt_secret.get_secret_value(), algorithm=ALGORITHM
        )
        response = client.post(
            "/experiments", json={"scope": "all"}, headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == expected


def test_metrics_and_comparison(client: TestClient) -> None:
    page = client.get("/experiments?limit=1").json()
    assert page["total"] == 2
    assert page["items"][0]["id"] == ARCHIVED_ID
    assert page["items"][0]["dataset"]["version"]
    assert page["items"][0]["status"] == "completed"
    metrics = client.get(f"/experiments/{ARCHIVED_ID}/metrics?scope=all")
    assert metrics.status_code == 200
    values = metrics.json()["metrics"]
    assert len(values) == 12
    assert {m["threads"] for m in values} == {1915}
    params = {"experiment_id": ARCHIVED_ID, "left": "legacy", "right": "rank_probability"}
    compare = client.get("/models/compare", params=params)
    assert compare.status_code == 200
    assert compare.json()["right_minus_left"] == pytest.approx(0.0063324915507312445)
    assert client.get("/models/compare", params={**params, "right": "legacy"}).status_code == 400
    assert client.get("/models/compare", params={**params, "scope": "missing"}).status_code == 404
    assert client.get("/experiments/missing/metrics").status_code == 404


@pytest.mark.parametrize("scope,threads", [("all", 1915), ("diy.stackexchange.com", 412)])
def test_replay_persists_metrics(
    client: TestClient, settings: Settings, scope: str, threads: int
) -> None:
    token = editor_token(client, settings)
    headers = {"Authorization": f"Bearer {token}"}
    invalid = client.post("/experiments", json={"scope": "unknown"}, headers=headers)
    assert invalid.status_code == 422
    response = client.post("/experiments", json={"scope": scope}, headers=headers)
    assert response.status_code == 201
    result = response.json()
    assert result["experiment"]["origin"] == "replay"
    assert result["experiment"]["parameters"]["evaluation_scope"] == scope
    assert client.get("/experiments").json()["total"] == 3

    with TestClient(create_app(settings)) as restarted:
        persisted = restarted.get(response.headers["Location"])
        assert persisted.status_code == 200
        assert persisted.json()["experiment"] == result["experiment"]
        replayed = restarted.get(response.headers["Location"], params={"scope": scope})
        archived = restarted.get(f"/experiments/{ARCHIVED_ID}/metrics", params={"scope": scope})
        for current, original in zip(
            replayed.json()["metrics"], archived.json()["metrics"], strict=True
        ):
            assert current["threads"] == original["threads"] == threads
            assert current["metric"] == original["metric"]
            assert current["model"] == original["model"]
            assert current["value"] == pytest.approx(original["value"], abs=1e-10)


def test_forward_uses_saved_weights(client: TestClient) -> None:
    example = json.loads((ROOT / "service" / "forward-example.json").read_text())
    result = client.post("/forward", json=example)
    assert result.status_code == 200
    assert result.json()["best_candidate_ids"] == ["q2"]
    assert [row["score"] for row in result.json()["scores"]] == pytest.approx(
        [-0.010424672465572129, 0.010424672465572136], abs=1e-12
    )
    info = client.get("/models").json()
    assert all(len(entry["features"]) == 26 for entry in info)
    same = [dict(id="q1", features=[0] * 26), dict(id="q2", features=[0] * 26)]
    tied = client.post("/forward", json={"model": "ridge_before", "candidates": same})
    assert tied.json()["best_candidate_ids"] == ["q1", "q2"]
    assert client.post("/forward", json={"candidates": [same[0], same[0]]}).status_code == 422
