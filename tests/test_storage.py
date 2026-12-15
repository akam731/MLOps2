"""Vérifie l'écriture atomique et le schéma du stockage PostgreSQL."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from psycopg.types.json import Jsonb

from monitoring import storage


class FakeConnection:
    def __init__(self) -> None:
        self.statements: list[tuple[str, Any]] = []
        self.closed = False

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, *_: Any) -> None:
        self.closed = True

    def execute(self, sql: str, params: Any = None) -> None:
        self.statements.append((sql, params))


def test_one_batch_request_writes_two_predictions_on_same_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection()
    connection_args: list[tuple[str, int, str]] = []

    def fake_connect(url: str, *, connect_timeout: int, sslmode: str) -> FakeConnection:
        connection_args.append((url, connect_timeout, sslmode))
        return connection

    monkeypatch.setattr(storage.psycopg, "connect", fake_connect)
    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    event = storage.RequestEvent(
        id=uuid4(), created_at=datetime.now(timezone.utc), method="POST",
        endpoint="/ask/batch", http_status=200, duration_ms=25.0,
        inference_ms=12.0, model_version="test-model",
        predictions=[
            storage.PredictionEvent(position=0, inputs={"AMT_CREDIT": 100}, predicted_class=0, score=0.1),
            storage.PredictionEvent(position=1, inputs={"AMT_CREDIT": 200}, predicted_class=1, score=0.9),
        ],
    )

    assert storage.save_event(event) is True
    assert connection_args == [("postgresql://test", 5, "require")]
    assert connection.closed
    assert len(connection.statements) == 3
    request_params = connection.statements[0][1]
    assert request_params[0] == event.id
    assert request_params[-1] == 2
    prediction_params = connection.statements[2][1]
    assert prediction_params[1] == 1
    assert isinstance(prediction_params[2], Jsonb)
    assert prediction_params[3:] == (1, 0.9)


def test_missing_connection_url_disables_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    event = storage.RequestEvent(
        id=uuid4(), created_at=datetime.now(timezone.utc), method="GET",
        endpoint="/health", http_status=200, duration_ms=1.0,
    )
    assert storage.save_event(event) is False


def test_schema_has_request_prediction_link_and_constraints() -> None:
    schema = (Path(__file__).resolve().parents[1] / "sql" / "schema.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS api_requests" in schema
    assert "CREATE TABLE IF NOT EXISTS predictions" in schema
    assert "REFERENCES api_requests(id) ON DELETE CASCADE" in schema
    assert "UNIQUE (request_id, position)" in schema
