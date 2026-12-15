"""Vérifie les commandes sans toucher à la base Supabase réelle."""

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import analyze_drift, init_db


def test_init_db_uses_configured_url(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[str] = []
    monkeypatch.setattr(init_db, "load_dotenv", lambda **_: None)
    monkeypatch.setattr(init_db, "create_schema", calls.append)
    monkeypatch.setenv("DATABASE_URL", "postgresql://test")

    init_db.main()

    assert calls == ["postgresql://test"]
    assert "Tables api_requests et predictions prêtes" in capsys.readouterr().out


def test_init_db_refuses_missing_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(init_db, "load_dotenv", lambda **_: None)
    with pytest.raises(SystemExit, match="DATABASE_URL manque"):
        init_db.main()


def test_analysis_script_writes_operational_and_drift_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = tmp_path / "base_data.csv"
    pd.DataFrame({"AMT_CREDIT": list(range(50))}).to_csv(reference, index=False)
    requests = pd.DataFrame({
        "http_status": [200] * 40, "duration_ms": [20.0] * 40,
        "inference_ms": [5.0] * 40,
    })
    predictions = pd.DataFrame({"predicted_class": [0] * 40, "score": [0.2] * 40})
    current = pd.DataFrame({"AMT_CREDIT": list(range(100, 140))})
    monkeypatch.setattr(analyze_drift, "load_dotenv", lambda **_: None)
    monkeypatch.setattr(analyze_drift, "load_production", lambda *_: (requests, predictions, current))
    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    output = tmp_path / "reports" / "monitoring_drift.html"
    json_output = tmp_path / "reports" / "monitoring.json"

    analyze_drift.main([
        "--reference", str(reference), "--output", str(output),
        "--json-output", str(json_output),
    ])

    assert output.exists()
    assert not output.with_name("monitoring.html").exists()
    result = json.loads(json_output.read_text(encoding="utf-8"))
    assert result["operations"]["requests"] == 40
    assert result["drift"]["status"] == "drift_detected"


def test_analysis_script_handles_no_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = tmp_path / "base_data.csv"
    pd.DataFrame({"AMT_CREDIT": [100, 200]}).to_csv(reference, index=False)
    monkeypatch.setattr(analyze_drift, "load_dotenv", lambda **_: None)
    monkeypatch.setattr(
        analyze_drift, "load_production",
        lambda *_: (pd.DataFrame(), pd.DataFrame(), pd.DataFrame()),
    )
    monkeypatch.setenv("DATABASE_URL", "postgresql://test")
    output = tmp_path / "monitoring_drift.html"
    json_output = tmp_path / "monitoring.json"
    output.write_text("ancien résultat", encoding="utf-8")

    analyze_drift.main([
        "--reference", str(reference), "--output", str(output),
        "--json-output", str(json_output),
    ])

    result = json.loads(json_output.read_text(encoding="utf-8"))
    assert result["drift"]["status"] == "insufficient_data"
    assert result["operations"]["requests"] == 0
    assert not output.exists()


def test_analysis_script_requires_reference(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        analyze_drift.main(["--reference", str(tmp_path / "absent.csv")])
    assert error.value.code == 2
    assert "Référence absente" in capsys.readouterr().err
