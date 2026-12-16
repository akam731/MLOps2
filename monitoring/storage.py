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
_INSERT_LOG_SQL = (_SQL_DIR / "insert_log.sql").read_text(encoding="utf-8")
_LOCK_INPUT_SQL = (_SQL_DIR / "lock_input.sql").read_text(encoding="utf-8")
_SELECT_INPUT_SQL = (_SQL_DIR / "select_input.sql").read_text(encoding="utf-8")
_INSERT_INPUT_SQL = (_SQL_DIR / "insert_input.sql").read_text(encoding="utf-8")
_INSERT_OUTPUT_SQL = (_SQL_DIR / "insert_output.sql").read_text(encoding="utf-8")


@dataclass(frozen=True)
class PredictionEvent:
    """Associe les variables d'un client à la sortie du modèle."""

    position: int
    datas: dict[str, Any]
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
    """Écrit un log, réutilise les entrées identiques et garde chaque sortie."""

    url = os.getenv("DATABASE_URL")
    if not url:
        return False
    with psycopg.connect(url, connect_timeout=5, sslmode="require") as connection:
        connection.execute(
            _INSERT_LOG_SQL,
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
        if event.predictions:
            # Sérialise la recherche et l'insertion pour éviter deux entrées identiques.
            connection.execute(_LOCK_INPUT_SQL)
        for prediction in event.predictions:
            datas = Jsonb(prediction.datas)
            existing = connection.execute(_SELECT_INPUT_SQL, (datas,)).fetchone()
            input_id = (
                existing[0]
                if existing is not None
                else connection.execute(_INSERT_INPUT_SQL, (datas,)).fetchone()[0]
            )
            connection.execute(
                _INSERT_OUTPUT_SQL,
                (
                    event.id,
                    input_id,
                    prediction.position,
                    prediction.predicted_class,
                    prediction.score,
                ),
            )
    return True
