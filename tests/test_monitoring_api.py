"""Vérifie les événements produits par les appels HTTP, sans base externe."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app as app_module
from monitoring.storage import RequestEvent

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture()
def events(monkeypatch: pytest.MonkeyPatch) -> list[RequestEvent]:
    recorded: list[RequestEvent] = []

    def capture(event: RequestEvent) -> bool:
        recorded.append(event)
        return True

    monkeypatch.setattr(app_module, "save_event", capture)
    monkeypatch.setenv("INTERNAL_API_KEY", "test-secret")
    return recorded


def _record() -> dict[str, Any]:
    return json.loads((FIXTURES / "aggregated_record.json").read_text(encoding="utf-8"))


def test_other_routes_are_not_stored(events: list[RequestEvent]) -> None:
    client = TestClient(app_module.app)

    assert client.get("/health").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/ask").status_code == 405
    assert events == []


def test_success_stores_validated_inputs_and_score(events: list[RequestEvent]) -> None:
    response = TestClient(app_module.app).post(
        "/ask", headers={"X-API-Key": "test-secret"}, json=_record()
    )

    assert response.status_code == 200
    assert len(events) == 1
    event = events[0]
    assert response.headers["X-Request-ID"] == str(event.id)
    assert event.endpoint == "/ask"
    assert event.http_status == 200
    assert event.duration_ms >= event.inference_ms >= 0
    assert event.model_version.startswith("sha256:")
    assert len(event.predictions) == 1
    prediction = event.predictions[0]
    assert prediction.predicted_class == response.json()["prediction"]
    assert 0 <= prediction.score <= 1
    assert prediction.inputs["AMT_CREDIT"] == _record()["AMT_CREDIT"]
    assert "SK_ID_CURR" not in prediction.inputs
    assert "TARGET" not in prediction.inputs


def test_batch_keeps_one_request_and_two_predictions(events: list[RequestEvent]) -> None:
    rows = json.loads((FIXTURES / "aggregated_batch.json").read_text(encoding="utf-8"))
    response = TestClient(app_module.app).post(
        "/ask/batch", headers={"X-API-Key": "test-secret"}, json=rows
    )

    assert response.status_code == 200
    assert len(events) == 1
    assert events[0].endpoint == "/ask/batch"
    assert [item.position for item in events[0].predictions] == [0, 1]
    assert [item.predicted_class for item in events[0].predictions] == response.json()["predictions"]


def test_refused_calls_store_status_without_payload(events: list[RequestEvent]) -> None:
    client = TestClient(app_module.app)
    unauthorized = client.post("/ask", headers={"X-API-Key": "wrong"}, json=_record())
    invalid = _record()
    invalid.pop("AMT_CREDIT")
    rejected = client.post("/ask", headers={"X-API-Key": "test-secret"}, json=invalid)

    assert unauthorized.status_code == 401
    assert rejected.status_code == 422
    assert [event.error_code for event in events] == ["unauthorized", "invalid_input"]
    assert all(not event.predictions for event in events)
    assert all("test-secret" not in (event.error_message or "") for event in events)


def test_unexpected_error_is_recorded_as_500(
    events: list[RequestEvent], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_: Any) -> Any:
        raise RuntimeError("Détail interne à ne pas enregistrer")

    monkeypatch.setattr(app_module.scoring_model, "predict_with_scores", fail)
    response = TestClient(app_module.app, raise_server_exceptions=False).post(
        "/ask", headers={"X-API-Key": "test-secret"}, json=_record()
    )

    assert response.status_code == 500
    assert len(events) == 1
    assert events[0].error_code == "server_error"
    assert "Détail interne" not in (events[0].error_message or "")
    assert not events[0].predictions


def test_database_failure_does_not_change_prediction(
    events: list[RequestEvent], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    del events

    def fail(_: RequestEvent) -> None:
        raise ConnectionError("secret-database-url")

    monkeypatch.setattr(app_module, "save_event", fail)
    response = TestClient(app_module.app).post(
        "/ask", headers={"X-API-Key": "test-secret"}, json=_record()
    )

    assert response.status_code == 200
    assert "Échec de l'enregistrement" in caplog.text
    assert "secret-database-url" not in caplog.text
