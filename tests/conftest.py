"""Isole la suite de tests de la base de production configurée dans .env."""

import pytest


@pytest.fixture(autouse=True)
def no_production_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empêche tout test d'écrire dans la base Supabase de l'utilisateur."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
