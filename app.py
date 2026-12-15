"""Expose l'API de santé et de prédiction du projet MLOps."""

import hashlib
import logging
import os
import secrets
from datetime import datetime, timezone
from functools import lru_cache
from time import perf_counter
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Body, Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from dotenv import load_dotenv
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from model.model import DEFAULT_MODEL_PATH, Model
from model.preprocessing import AggregatedRecord
from monitoring.storage import PredictionEvent, RequestEvent, save_event

# Charge les variables locales sans remplacer celles déjà définies par Render.
load_dotenv(override=False)

app = FastAPI(title="MLOps 2 API")

# Cette instance unique conserve le modèle chargé pour toutes les requêtes du processus.
scoring_model = Model()
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
logger = logging.getLogger(__name__)
if not os.getenv("DATABASE_URL"):
    logger.warning("DATABASE_URL absente : les appels de prédiction ne seront pas stockés")


@lru_cache(maxsize=1)
def model_version() -> str:
    """Identifie l'artefact réellement déployé sans charger le modèle."""
    digest = hashlib.sha256(DEFAULT_MODEL_PATH.read_bytes()).hexdigest()
    return f"sha256:{digest[:16]}"


def _error_fields(http_status: int) -> tuple[str | None, str | None]:
    """Produit un motif exploitable sans enregistrer le contenu refusé."""
    if http_status == 401:
        return "unauthorized", "Authentification refusée"
    if http_status == 422:
        return "invalid_input", "Données d'entrée invalides"
    if http_status >= 500:
        return "server_error", "Erreur interne"
    if http_status >= 400:
        return "http_error", "Requête refusée"
    return None, None


@app.middleware("http")
async def record_request(request: Request, call_next: Any) -> Any:
    """Stocke uniquement les appels POST de prédiction, y compris les refus."""
    if request.method != "POST" or request.url.path not in {"/ask", "/ask/batch"}:
        return await call_next(request)
    started = perf_counter()
    request_id = uuid4()
    http_status = 500
    try:
        response = await call_next(request)
        http_status = response.status_code
        response.headers["X-Request-ID"] = str(request_id)
        return response
    finally:
        error_code, error_message = _error_fields(http_status)
        event = RequestEvent(
            id=request_id,
            created_at=datetime.now(timezone.utc),
            method=request.method,
            endpoint=request.url.path,
            http_status=http_status,
            duration_ms=(perf_counter() - started) * 1000,
            inference_ms=getattr(request.state, "inference_ms", None),
            error_code=error_code,
            error_message=error_message,
            model_version=model_version(),
            predictions=getattr(request.state, "predictions", []),
        )
        try:
            await run_in_threadpool(save_event, event)
        except Exception as error:
            logger.error(
                "Échec de l'enregistrement du monitoring (%s, requête %s)",
                type(error).__name__,
                request_id,
            )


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


def _predict_or_422(records: Any, request: Request) -> tuple[Any, Any]:
    """Convertit les erreurs de données en réponse HTTP 422."""
    started = perf_counter()
    try:
        return scoring_model.predict_with_scores(records)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
    finally:
        request.state.inference_ms = (perf_counter() - started) * 1000


def _record_predictions(
    request: Request,
    records: list[AggregatedRecord],
    classes: Any,
    scores: Any,
) -> None:
    """Associe chaque client validé à sa classe et à son score."""
    request.state.predictions = [
        PredictionEvent(
            position=index,
            inputs=record.model_dump(mode="json", exclude={"SK_ID_CURR", "TARGET"}),
            predicted_class=int(classes[index]),
            score=float(scores[index]),
        )
        for index, record in enumerate(records)
    ]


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
    request: Request,
    _: Annotated[None, Depends(require_internal_api_key)],
) -> PredictionResponse:
    """Retourne la prédiction d'un seul client agrégé."""
    classes, scores = _predict_or_422(record, request)
    _record_predictions(request, [record], classes, scores)
    return PredictionResponse(prediction=int(classes[0]))


@app.post(
    "/ask/batch",
    response_model=BatchPredictionResponse,
    responses={status.HTTP_401_UNAUTHORIZED: {"description": "Unauthorized"}},
)
def ask_batch(
    records: Annotated[list[AggregatedRecord], Body(min_length=1)],
    request: Request,
    _: Annotated[None, Depends(require_internal_api_key)],
) -> BatchPredictionResponse:
    """Retourne les prédictions d'une liste de clients agrégés."""
    predictions, scores = _predict_or_422(records, request)
    _record_predictions(request, records, predictions, scores)
    return BatchPredictionResponse(
        predictions=[int(prediction) for prediction in predictions]
    )
