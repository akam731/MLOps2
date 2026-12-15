"""Mesures opérationnelles et dérive des variables d'entrée."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def operational_metrics(requests: pd.DataFrame, predictions: pd.DataFrame) -> dict[str, Any]:
    """Calcule des indicateurs par appel et par client prédit."""
    if requests.empty:
        return {
            "requests": 0,
            "predictions": 0,
            "error_rate": None,
            "latency_p50_ms": None,
            "latency_p95_ms": None,
            "inference_p95_ms": None,
            "status_counts": {},
            "class_counts": {},
            "score_histogram": [],
        }

    statuses = pd.to_numeric(requests["http_status"])
    latencies = pd.to_numeric(requests["duration_ms"])
    inference = pd.to_numeric(requests["inference_ms"], errors="coerce").dropna()
    classes = predictions["predicted_class"].value_counts() if not predictions.empty else pd.Series(dtype=int)
    scores = (
        pd.to_numeric(predictions["score"], errors="coerce").dropna()
        if not predictions.empty else pd.Series(dtype=float)
    )
    histogram = np.histogram(scores, bins=np.linspace(0, 1, 11))[0].tolist() if not scores.empty else []

    return {
        "requests": int(len(requests)),
        "predictions": int(len(predictions)),
        "error_rate": float((statuses >= 400).mean()),
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "inference_p95_ms": float(np.percentile(inference, 95)) if not inference.empty else None,
        "status_counts": {str(key): int(value) for key, value in statuses.value_counts().items()},
        "class_counts": {str(key): int(value) for key, value in classes.items()},
        "score_histogram": histogram,
    }


def comparable_inputs(
    reference: pd.DataFrame, current: pd.DataFrame, selected: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Aligne les variables comparables en excluant identifiants et cible."""
    excluded = {"SK_ID_CURR", "TARGET"}
    common = (set(reference.columns) & set(current.columns)) - excluded
    if selected is not None:
        missing = set(selected) - common
        if missing:
            raise ValueError(f"Variables demandées absentes : {', '.join(sorted(missing))}")
    columns = sorted(common if selected is None else common & set(selected))
    if not columns:
        raise ValueError("Aucune variable commune entre référence et production")

    ref = reference[columns].copy()
    cur = current[columns].copy()
    for column in columns:
        ref_num = pd.to_numeric(ref[column], errors="coerce")
        cur_num = pd.to_numeric(cur[column], errors="coerce")
        ref_valid = ref[column].notna()
        cur_valid = cur[column].notna()
        numeric = (
            (not ref_valid.any() or ref_num[ref_valid].notna().all())
            and (not cur_valid.any() or cur_num[cur_valid].notna().all())
        )
        if numeric:
            ref[column] = ref_num.astype(float)
            cur[column] = cur_num.astype(float)
        else:
            ref[column] = ref[column].astype(str)
            cur[column] = cur[column].astype(str)
    return ref, cur, columns


def drift_metrics(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    report_path: Path,
    *,
    min_samples: int = 30,
    selected: list[str] | None = None,
) -> dict[str, Any]:
    """Produit le rapport Evidently et résume les variables en dérive."""
    ref, cur, columns = comparable_inputs(reference, current, selected)
    if len(ref) < min_samples or len(cur) < min_samples:
        return {
            "status": "insufficient_data",
            "reference_rows": len(ref),
            "current_rows": len(cur),
            "min_samples": min_samples,
            "columns": len(columns),
            "drifted_columns": [],
            "report": None,
        }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = Report(
        [DataDriftPreset(columns=columns, method="psi", threshold=0.2, drift_share=0.5)]
    ).run(cur, ref)
    snapshot.save_html(str(report_path))
    drifted = []
    for metric in snapshot.dict()["metrics"]:
        config = metric.get("config", {})
        if config.get("type") != "evidently:metric_v2:ValueDrift":
            continue
        value = float(metric["value"])
        threshold = float(config["threshold"])
        if value > threshold:
            drifted.append({"column": config["column"], "psi": value})
    drifted.sort(key=lambda item: item["psi"], reverse=True)
    return {
        "status": "drift_detected" if drifted else "stable",
        "reference_rows": len(ref),
        "current_rows": len(cur),
        "min_samples": min_samples,
        "columns": len(columns),
        "drifted_columns": drifted,
        "report": report_path.name,
    }


def alert_status(
    metrics: dict[str, Any], drift: dict[str, Any], *,
    error_threshold: float, latency_p95_threshold_ms: float,
) -> dict[str, bool | None]:
    """Retourne des alertes exploitables par un autre outil."""
    error_rate = metrics["error_rate"]
    latency = metrics["latency_p95_ms"]
    return {
        "error_rate": None if error_rate is None else error_rate > error_threshold,
        "latency_p95": None if latency is None else latency > latency_p95_threshold_ms,
        "data_drift": (
            None if drift["status"] == "insufficient_data"
            else drift["status"] == "drift_detected"
        ),
    }
