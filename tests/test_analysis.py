"""Vérifie les mesures et la détection du drift sur des données synthétiques."""

from pathlib import Path

import pandas as pd
import pytest

from monitoring.analysis import alert_status, comparable_inputs, drift_metrics, operational_metrics


def test_operational_metrics_detect_errors_and_latency() -> None:
    requests = pd.DataFrame({
        "http_status": [200, 200, 422, 500],
        "duration_ms": [10.0, 20.0, 30.0, 1000.0],
        "inference_ms": [4.0, 5.0, None, None],
    })
    predictions = pd.DataFrame({
        "predicted_class": [0, 1], "score": [0.1, 0.9]
    })

    metrics = operational_metrics(requests, predictions)

    assert metrics["error_rate"] == 0.5
    assert metrics["predictions"] == 2
    assert metrics["latency_p95_ms"] > 100
    assert metrics["inference_p95_ms"] > 4
    assert metrics["class_counts"] == {"0": 1, "1": 1}
    assert sum(metrics["score_histogram"]) == 2


def test_empty_operations_are_explicit() -> None:
    metrics = operational_metrics(pd.DataFrame(), pd.DataFrame())
    assert metrics["requests"] == 0
    assert metrics["error_rate"] is None


def test_comparison_excludes_identifier_and_aligns_types() -> None:
    reference = pd.DataFrame({"SK_ID_CURR": [1, 2], "AMT_CREDIT": [100, 200], "segment": ["A", "B"]})
    current = pd.DataFrame({"AMT_CREDIT": ["300", "400"], "segment": ["A", "B"]})

    ref, cur, columns = comparable_inputs(reference, current)

    assert "SK_ID_CURR" not in columns
    assert ref["AMT_CREDIT"].dtype.kind == "f"
    assert cur["AMT_CREDIT"].tolist() == [300.0, 400.0]
    with pytest.raises(ValueError, match="Variables demandées absentes"):
        comparable_inputs(reference, current, ["UNKNOWN"])


def test_small_sample_is_not_claimed_as_drift(tmp_path: Path) -> None:
    reference = pd.DataFrame({"amount": [1, 2, 3]})
    current = pd.DataFrame({"amount": [100, 200, 300]})
    report_path = tmp_path / "drift.html"

    result = drift_metrics(reference, current, report_path, min_samples=30)

    assert result["status"] == "insufficient_data"
    assert not report_path.exists()


def test_evidently_report_flags_shifted_distribution(tmp_path: Path) -> None:
    reference = pd.DataFrame({"amount": list(range(50)), "segment": ["A", "B"] * 25})
    current = pd.DataFrame({"amount": list(range(100, 150)), "segment": ["A", "B"] * 25})
    report_path = tmp_path / "drift.html"

    result = drift_metrics(reference, current, report_path, min_samples=30)

    assert result["status"] == "drift_detected"
    assert any(item["column"] == "amount" for item in result["drifted_columns"])
    assert report_path.exists()


def test_operational_alerts() -> None:
    metrics = operational_metrics(
        pd.DataFrame({"http_status": [500], "duration_ms": [2000.0], "inference_ms": [None]}),
        pd.DataFrame(),
    )
    drift = {
        "status": "insufficient_data", "reference_rows": 100, "current_rows": 0,
        "columns": 0, "drifted_columns": [], "report": None,
    }

    assert alert_status(
        metrics, drift, error_threshold=0.05, latency_p95_threshold_ms=1000
    ) == {"error_rate": True, "latency_p95": True, "data_drift": None}
