import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app as app_module
from app import app, health_check

client = TestClient(app)
FIXTURES_PATH = Path(__file__).parent / "fixtures"


def _read_json_fixture(filename: str) -> Any:
    """Lit une fixture JSON issue des données agrégées."""
    return json.loads((FIXTURES_PATH / filename).read_text(encoding="utf-8"))


def _valid_aggregated_record() -> dict[str, Any]:
    """Retourne une copie de la vraie ligne agrégée utilisée par les tests."""
    return _read_json_fixture("unique.json")


@pytest.fixture()
def api_key(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Configure et retourne l'en-tête de sécurité des tests."""
    monkeypatch.setenv("INTERNAL_API_KEY", "test-secret")
    return {"X-API-Key": "test-secret"}


def test_health_check_returns_ok() -> None:
    assert health_check() == {"status": "ok"}


def test_health_route_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_one_prediction(api_key: dict[str, str]) -> None:
    response = client.post(
        "/ask",
        headers=api_key,
        json=_read_json_fixture("unique.json"),
    )

    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)


def test_ask_batch_returns_one_prediction_per_client(
    api_key: dict[str, str],
) -> None:
    response = client.post(
        "/ask/batch",
        headers=api_key,
        json=_read_json_fixture("batch.json"),
    )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
    assert set(response.json()["predictions"]) <= {0, 1}


def test_batch_2_has_ten_positive_and_five_negative_predictions(
    api_key: dict[str, str],
) -> None:
    response = client.post(
        "/ask/batch",
        headers=api_key,
        json=_read_json_fixture("batch_2.json"),
    )

    assert response.status_code == 200
    assert response.json()["predictions"] == [1] * 10 + [0] * 5


def test_ask_batch_calls_model_only_once(
    api_key: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Any] = []

    def fake_predict(records: Any) -> tuple[list[int], list[float]]:
        """Simule une seule prédiction groupée."""
        calls.append(records)
        return [0, 1], [0.2, 0.8]

    monkeypatch.setattr(app_module.scoring_model, "predict_with_scores", fake_predict)
    record = _valid_aggregated_record()

    response = client.post(
        "/ask/batch",
        headers=api_key,
        json=[record, {**record, "SK_ID_CURR": 100002}],
    )

    assert response.status_code == 200
    assert response.json() == {"predictions": [0, 1]}
    assert len(calls) == 1
    assert len(calls[0]) == 2


def test_prediction_is_unauthorized_when_api_key_is_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("INTERNAL_API_KEY", raising=False)

    response = client.post(
        "/ask",
        headers={"X-API-Key": "test-secret"},
        json=_valid_aggregated_record(),
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Unauthorized"


def test_prediction_rejects_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERNAL_API_KEY", "test-secret")

    response = client.post("/ask", json=_valid_aggregated_record())

    assert response.status_code == 401
    assert response.json()["detail"] == "Unauthorized"


def test_prediction_rejects_invalid_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERNAL_API_KEY", "test-secret")

    response = client.post(
        "/ask",
        headers={"X-API-Key": "wrong-secret"},
        json=_valid_aggregated_record(),
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Clé API invalide"


def test_ask_rejects_missing_required_field(api_key: dict[str, str]) -> None:
    record = _valid_aggregated_record()
    record.pop("AMT_CREDIT")

    response = client.post("/ask", headers=api_key, json=record)

    assert response.status_code == 422


def test_ask_rejects_missing_model_column(api_key: dict[str, str]) -> None:
    record = _valid_aggregated_record()
    record.pop("CNT_CHILDREN")

    response = client.post("/ask", headers=api_key, json=record)

    assert response.status_code == 422
    assert "CNT_CHILDREN" in response.json()["detail"]


def test_ask_rejects_null_value(api_key: dict[str, str]) -> None:
    record = _valid_aggregated_record()
    record["EXT_SOURCE_1"] = None

    response = client.post("/ask", headers=api_key, json=record)

    assert response.status_code == 422
    assert "EXT_SOURCE_1" in response.json()["detail"]


@pytest.mark.parametrize("invalid_value", ["NaN", "Infinity", "-Infinity"])
def test_ask_rejects_non_finite_value(
    invalid_value: str, api_key: dict[str, str]
) -> None:
    record = _valid_aggregated_record()
    record["EXT_SOURCE_1"] = "__NON_FINITE__"
    body = json.dumps(record).replace('"__NON_FINITE__"', invalid_value)

    response = client.post(
        "/ask",
        headers={**api_key, "Content-Type": "application/json"},
        content=body,
    )

    assert response.status_code == 422
    assert "EXT_SOURCE_1" in response.json()["detail"]


def test_ask_rejects_wrong_type(api_key: dict[str, str]) -> None:
    record = _valid_aggregated_record()
    record["AMT_CREDIT"] = "invalid"

    response = client.post("/ask", headers=api_key, json=record)

    assert response.status_code == 422


def test_ask_batch_rejects_empty_list(api_key: dict[str, str]) -> None:
    response = client.post("/ask/batch", headers=api_key, json=[])

    assert response.status_code == 422
