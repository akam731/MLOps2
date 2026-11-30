"""Expose l'API de santé et de prédiction du projet MLOps."""

import os
import secrets
from typing import Annotated, Any

from fastapi import Body, Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from dotenv import load_dotenv
from pydantic import BaseModel

from model.model import Model
from model.preprocessing import AggregatedRecord

# Charge les variables locales sans remplacer celles déjà définies par Render.
load_dotenv(override=False)

app = FastAPI(title="MLOps 2 API")

# Cette instance unique conserve le modèle chargé pour toutes les requêtes du processus.
scoring_model = Model()
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class PredictionResponse(BaseModel):
    """Décrit la réponse d'une prédiction unique."""

    prediction: int


class BatchPredictionResponse(BaseModel):
    """Décrit la réponse de plusieurs prédictions."""

    predictions: list[int]


def health_check() -> dict[str, str]:
    """Retourne l'état de santé de l'API."""
    return {"status": "ok"}


def require_internal_api_key(
    api_key: Annotated[str | None, Security(api_key_header)],
) -> None:
    """Vérifie la clé API interne transmise dans l'en-tête."""
    expected_key = os.getenv("INTERNAL_API_KEY")
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
        )
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
        )
    if not secrets.compare_digest(api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Clé API invalide",
        )


def _predict_or_422(records: Any) -> Any:
    """Convertit les erreurs de données en réponse HTTP 422."""
    try:
        return scoring_model.predict(records)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error


@app.get("/health")
def get_health() -> dict[str, str]:
    """Expose l'état de santé de l'API par HTTP."""
    return health_check()


@app.post(
    "/ask",
    response_model=PredictionResponse,
    responses={status.HTTP_401_UNAUTHORIZED: {"description": "Unauthorized"}},
)
def ask(
    record: AggregatedRecord,
    _: Annotated[None, Depends(require_internal_api_key)],
) -> PredictionResponse:
    """Retourne la prédiction d'un seul client agrégé."""
    predictions = _predict_or_422(record)
    return PredictionResponse(prediction=int(predictions[0]))


@app.post(
    "/ask/batch",
    response_model=BatchPredictionResponse,
    responses={status.HTTP_401_UNAUTHORIZED: {"description": "Unauthorized"}},
)
def ask_batch(
    records: Annotated[list[AggregatedRecord], Body(min_length=1)],
    _: Annotated[None, Depends(require_internal_api_key)],
) -> BatchPredictionResponse:
    """Retourne les prédictions d'une liste de clients agrégés."""
    predictions = _predict_or_422(records)
    return BatchPredictionResponse(
        predictions=[int(prediction) for prediction in predictions]
    )
