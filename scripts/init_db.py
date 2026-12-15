"""Crée les tables de monitoring dans la base PostgreSQL configurée."""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "sql" / "schema.sql"


def create_schema(url: str) -> None:
    """Exécute le script SQL de création des tables existantes ou manquantes."""
    with psycopg.connect(url, connect_timeout=10, sslmode="require") as connection:
        connection.execute(SCHEMA_PATH.read_text(encoding="utf-8"))


def main() -> None:
    """Lit DATABASE_URL et initialise les tables sans effacer les données."""

    load_dotenv(override=False)
    url = os.getenv("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL manque dans l'environnement ou le fichier .env")
    try:
        create_schema(url)
    except psycopg.Error as error:
        raise SystemExit(
            f"Connexion ou initialisation impossible ({type(error).__name__}). "
            "Vérifiez DATABASE_URL et l'accès réseau à Supabase."
        ) from None
    print("Tables api_requests et predictions prêtes.")


if __name__ == "__main__":
    main()
