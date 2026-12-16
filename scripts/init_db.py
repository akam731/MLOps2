"""Crée les tables de monitoring, avec réinitialisation explicite si demandée."""

import argparse
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "sql" / "schema.sql"
RESET_PATH = Path(__file__).resolve().parents[1] / "sql" / "reset_monitoring.sql"


def create_schema(url: str, *, reset: bool = False) -> None:
    """Exécute les scripts SQL dans une transaction unique."""
    with psycopg.connect(url, connect_timeout=10, sslmode="require") as connection:
        if reset:
            connection.execute(RESET_PATH.read_text(encoding="utf-8"))
        connection.execute(SCHEMA_PATH.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    """Lit DATABASE_URL et initialise les tables de monitoring."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="Supprime les anciennes tables et leurs données")
    args = parser.parse_args(argv)
    load_dotenv(override=False)
    url = os.getenv("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL manque dans l'environnement ou le fichier .env")
    try:
        create_schema(url, reset=args.reset)
    except psycopg.Error as error:
        raise SystemExit(
            f"Connexion ou initialisation impossible ({type(error).__name__}). "
            "Vérifiez DATABASE_URL et l'accès réseau à Supabase."
        ) from None
    print("Tables input, output et log prêtes.")


if __name__ == "__main__":
    main()
