"""Application FastAPI du projet MLOps."""

from fastapi import FastAPI

app = FastAPI(title="MLOps 2 API")


def health_check() -> dict[str, str]:
    """Retourne l'état de santé de l'API."""
    return {"status": "ok"}


@app.get("/health")
def get_health() -> dict[str, str]:
    """Expose l'état de santé de l'API par HTTP."""
    return health_check()
