"""Vérifie la réutilisation des entrées et les liens entre les trois tables."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from psycopg.types.json import Jsonb

from monitoring import storage


class FakeResult:
    def __init__(self, row: tuple[int] | None = None) -> None:
        self.row = row

    def fetchone(self) -> tuple[int] | None:
        return self.row


class FakeConnection:
    def __init__(self) -> None:
        self.statements: list[tuple[str, Any]] = []
        self.inputs: dict[str, int] = {}
        self.closed = False

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, *_: Any) -> None:
        self.closed = True

    def execute(self, sql: str, params: Any = None) -> FakeResult:
        self.statements.append((sql, params))
        if sql == storage._SELECT_INPUT_SQL:
            key = json.dumps(params[0].obj, sort_keys=True)
            return FakeResult((self.inputs[key],) if key in self.inputs else None)
        if sql == storage._INSERT_INPUT_SQL:
            key = json.dumps(params[0].obj, sort_keys=True)
            input_id = len(self.inputs) + 1
            self.inputs[key] = input_id
            return FakeResult((input_id,))
        return FakeResult()


def test_repeated_batch_reuses_input_and_creates_every_output(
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
            storage.PredictionEvent(position=0, datas={"SK_ID_CURR": 1, "AMT_CREDIT": 100}, predicted_class=0, score=0.1),
            storage.PredictionEvent(position=1, datas={"AMT_CREDIT": 100, "SK_ID_CURR": 1}, predicted_class=1, score=0.9),
        ],
    )

    assert storage.save_event(event) is True
    repeated = storage.RequestEvent(
        id=uuid4(), created_at=datetime.now(timezone.utc), method="POST",
        endpoint="/ask", http_status=200, duration_ms=20.0,
        predictions=[storage.PredictionEvent(
            position=0, datas={"SK_ID_CURR": 1, "AMT_CREDIT": 100},
            predicted_class=0, score=0.2,
        )],
    )
    assert storage.save_event(repeated) is True
    assert connection_args == [("postgresql://test", 5, "require")] * 2
    assert connection.closed
    assert len(connection.inputs) == 1
    assert sum(sql == storage._INSERT_LOG_SQL for sql, _ in connection.statements) == 2
    assert sum(sql == storage._LOCK_INPUT_SQL for sql, _ in connection.statements) == 2
    assert sum(sql == storage._INSERT_INPUT_SQL for sql, _ in connection.statements) == 1
    assert sum(sql == storage._INSERT_OUTPUT_SQL for sql, _ in connection.statements) == 3
    request_params = connection.statements[0][1]
    assert request_params[0] == event.id
    assert request_params[-1] == 2
    input_params = next(params for sql, params in connection.statements if sql == storage._INSERT_INPUT_SQL)
    assert isinstance(input_params[0], Jsonb)
    outputs = [params for sql, params in connection.statements if sql == storage._INSERT_OUTPUT_SQL]
    assert [params[1] for params in outputs] == [1, 1, 1]
    assert outputs[1][2:] == (1, 1, 0.9)


def test_error_creates_only_log(monkeypatch: pytest.MonkeyPatch) -> None:
    connection = FakeConnection()
    monkeypatch.setattr(storage.psycopg, "connect", lambda *_, **__: connection)
    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    event = storage.RequestEvent(
        id=uuid4(), created_at=datetime.now(timezone.utc), method="POST",
        endpoint="/ask", http_status=422, duration_ms=1.0, error_code="invalid_input",
    )

    assert storage.save_event(event) is True
    assert [sql for sql, _ in connection.statements] == [storage._INSERT_LOG_SQL]


def test_missing_connection_url_disables_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    event = storage.RequestEvent(
        id=uuid4(), created_at=datetime.now(timezone.utc), method="GET",
        endpoint="/health", http_status=200, duration_ms=1.0,
    )
    assert storage.save_event(event) is False


def test_schema_has_three_linked_tables_and_explicit_reset() -> None:
    schema = (Path(__file__).resolve().parents[1] / "sql" / "schema.sql").read_text(encoding="utf-8")
    reset = (Path(__file__).resolve().parents[1] / "sql" / "reset_monitoring.sql").read_text(encoding="utf-8")
    assert "DROP TABLE" not in schema
    assert "DROP TABLE IF EXISTS public.predictions" in reset
    assert "DROP TABLE IF EXISTS public.api_requests" in reset
    assert 'DROP TABLE IF EXISTS public."input"' in reset
    assert 'CREATE TABLE IF NOT EXISTS public."input"' in schema
    assert 'CREATE TABLE IF NOT EXISTS public."output"' in schema
    assert 'CREATE TABLE IF NOT EXISTS public."log"' in schema
    assert 'REFERENCES public."input"(id)' in schema
    assert 'REFERENCES public."log"(id)' in schema
    assert "UNIQUE (log_id, position)" in schema
