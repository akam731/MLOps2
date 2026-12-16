"""Analyse les appels stockés et compare leurs variables à la référence."""

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from model.model import Model
from monitoring.analysis import alert_status, drift_metrics, operational_metrics

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
SELECT_REQUESTS_SQL = (SQL_DIR / "select_requests.sql").read_text(encoding="utf-8")
SELECT_PREDICTIONS_SQL = (SQL_DIR / "select_predictions.sql").read_text(encoding="utf-8")


def load_production(url: str, days: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lit chaque sortie et prétraite son entrée comme lors de l'inférence."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    with psycopg.connect(url, connect_timeout=10, sslmode="require", row_factory=dict_row) as connection:
        requests = connection.execute(SELECT_REQUESTS_SQL, (since,)).fetchall()
        predictions = connection.execute(SELECT_PREDICTIONS_SQL, (since,)).fetchall()
    input_rows = [row["datas"] for row in predictions]
    current = Model().preprocessing.transform(input_rows) if input_rows else pd.DataFrame()
    return pd.DataFrame(requests), pd.DataFrame(predictions), current


def main(argv: list[str] | None = None) -> None:
    """Génère les métriques JSON et, si possible, le rapport Evidently."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/reference_data.csv"))
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--min-samples", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("reports/monitoring_drift.html"), help="Rapport HTML Evidently")
    parser.add_argument("--json-output", type=Path, default=Path("reports/monitoring.json"), help="Métriques et alertes opérationnelles")
    parser.add_argument("--columns", nargs="+", help="Variables à comparer (toutes par défaut)")
    parser.add_argument("--error-threshold", type=float, default=0.05)
    parser.add_argument("--latency-p95-ms", type=float, default=1000)
    args = parser.parse_args(argv)
    if args.days < 1 or args.min_samples < 2 or not 0 <= args.error_threshold <= 1 or args.latency_p95_ms <= 0:
        parser.error("Paramètres invalides : jours positifs, échantillon ≥ 2, taux entre 0 et 1 et latence positive")
    if not args.reference.is_file():
        parser.error(f"Référence absente : {args.reference}. Ajoutez le CSV du projet précédent.")

    load_dotenv(override=False)
    url = os.getenv("DATABASE_URL")
    if not url:
        parser.error("DATABASE_URL manque dans l'environnement ou le fichier .env")

    reference = pd.read_csv(args.reference, low_memory=False)
    try:
        requests, predictions, current = load_production(url, args.days)
    except psycopg.Error as error:
        raise SystemExit(
            f"Lecture de PostgreSQL impossible ({type(error).__name__}). "
            "Vérifiez DATABASE_URL et l'initialisation des tables."
        ) from None
    if not current.empty:
        if set(reference.columns) != set(current.columns):
            parser.error("La référence doit contenir les mêmes variables prétraitées que le modèle.")
        reference = reference[current.columns]
    metrics = operational_metrics(requests, predictions)
    drift_path = args.output
    drift = drift_metrics(
        reference, current, drift_path,
        min_samples=args.min_samples, selected=args.columns,
    ) if not current.empty else {
        "status": "insufficient_data", "reference_rows": len(reference),
        "current_rows": 0, "min_samples": args.min_samples,
        "columns": 0, "drifted_columns": [], "report": None,
    }
    if drift["report"] is None:
        drift_path.unlink(missing_ok=True)
    machine_report = {
        "operations": metrics,
        "drift": drift,
        "alerts": alert_status(
            metrics, drift,
            error_threshold=args.error_threshold,
            latency_p95_threshold_ms=args.latency_p95_ms,
        ),
    }
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(machine_report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Métriques et alertes : {args.json_output}")
    if drift["report"]:
        print(f"Rapport de drift : {drift_path}")


if __name__ == "__main__":
    main()
