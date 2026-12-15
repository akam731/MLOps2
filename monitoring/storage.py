"""Persistance des appels API et des prédictions dans PostgreSQL."""

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

_SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
_INSERT_REQUEST_SQL = (_SQL_DIR / "insert_request.sql").read_text(encoding="utf-8")
_INSERT_PREDICTION_SQL = (_SQL_DIR / "insert_prediction.sql").read_text(encoding="utf-8")


@dataclass(frozen=True)
class PredictionEvent:
    """Associe les variables d'un client à la sortie du modèle."""

    position: int
    inputs: dict[str, Any]
    predicted_class: int
    score: float | None = None


@dataclass(frozen=True)
class RequestEvent:
    """Décrit un appel HTTP et ses éventuelles prédictions."""

    id: UUID
    created_at: datetime
    method: str
    endpoint: str
    http_status: int
    duration_ms: float
    inference_ms: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    model_version: str | None = None
    predictions: list[PredictionEvent] = field(default_factory=list)


def save_event(event: RequestEvent) -> bool:
    """Écrit l'appel et ses prédictions dans une transaction atomique."""

    url = os.getenv("DATABASE_URL")
    if not url:
        return False
    with psycopg.connect(url, connect_timeout=5, sslmode="require") as connection:
        connection.execute(
            _INSERT_REQUEST_SQL,
            (
                event.id,
                event.created_at,
                event.method,
                event.endpoint,
                event.http_status,
                event.duration_ms,
                event.inference_ms,
                event.error_code,
                event.error_message,
                event.model_version,
                len(event.predictions),
            ),
        )
        for prediction in event.predictions:
            connection.execute(
                _INSERT_PREDICTION_SQL,
                (
                    event.id,
                    prediction.position,
                    Jsonb(prediction.inputs),
                    prediction.predicted_class,
                    prediction.score,
                ),
            )
    return True
