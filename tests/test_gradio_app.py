import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import gradio_app


def test_load_fixture_text_returns_real_aggregate_client() -> None:
    record = json.loads(gradio_app.load_fixture_text("aggregated_record.json"))

    assert record["SK_ID_CURR"] == 102592


def test_uploaded_path_accepts_supported_values(tmp_path: Path) -> None:
    path = tmp_path / "record.json"

    assert gradio_app._uploaded_path(None) is None
    assert gradio_app._uploaded_path(path) == path
    assert gradio_app._uploaded_path(str(path)) == path
    assert gradio_app._uploaded_path(SimpleNamespace(name=str(path))) == path


def test_uploaded_path_rejects_invalid_value() -> None:
    with pytest.raises(TypeError, match="fichier transmis est invalide"):
        gradio_app._uploaded_path(object())


def test_read_input_accepts_json_text() -> None:
    single = gradio_app._read_input('{"SK_ID_CURR": 1}', None, batch=False)
    single_list = gradio_app._read_input('[{"SK_ID_CURR": 1}]', None, batch=False)
    batch = gradio_app._read_input('[{"SK_ID_CURR": 1}]', None, batch=True)

    assert single == {"SK_ID_CURR": 1}
    assert single_list == {"SK_ID_CURR": 1}
    assert batch == [{"SK_ID_CURR": 1}]


def test_read_input_accepts_json_and_csv_files(tmp_path: Path) -> None:
    json_path = tmp_path / "record.json"
    csv_path = tmp_path / "records.csv"
    json_path.write_text('{"SK_ID_CURR": 1}', encoding="utf-8")
    pd.DataFrame([{"SK_ID_CURR": 1}, {"SK_ID_CURR": 2}]).to_csv(
        csv_path, index=False
    )

    single = gradio_app._read_input(None, json_path, batch=False)
    batch = gradio_app._read_input(None, csv_path, batch=True)

    assert single == {"SK_ID_CURR": 1}
    assert batch == [{"SK_ID_CURR": 1}, {"SK_ID_CURR": 2}]


@pytest.mark.parametrize(
    ("data", "batch", "message"),
    [
        ([], True, "liste JSON non vide"),
        ({"SK_ID_CURR": 1}, True, "liste JSON non vide"),
        ([1], True, "objet JSON"),
        ([{"SK_ID_CURR": 1}, {"SK_ID_CURR": 2}], False, "exactement une ligne"),
        (1, False, "objet JSON"),
    ],
)
def test_validate_shape_rejects_invalid_data(
    data: object, batch: bool, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        gradio_app._validate_shape(data, batch=batch)


def test_read_input_rejects_missing_input_and_extension(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Ajoutez du JSON"):
        gradio_app._read_input(" ", None, batch=False)

    invalid_path = tmp_path / "record.txt"
    invalid_path.write_text("invalid", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON et CSV"):
        gradio_app._read_input(None, invalid_path, batch=False)


def test_gradio_predicts_with_real_model() -> None:
    record = gradio_app.load_fixture_text("aggregated_record.json")

    status, result = gradio_app.predict_single(record)

    assert "102592" in status
    assert result is not None
    assert result["prediction"] in (0, 1)


def test_predict_single_uses_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def fake_predict(data: object) -> list[int]:
        calls.append(data)
        return [1]

    monkeypatch.setattr(
        gradio_app, "scoring_model", SimpleNamespace(predict=fake_predict)
    )
    record = gradio_app.load_fixture_text("aggregated_record.json")

    status, result = gradio_app.predict_single(record)

    assert "102592" in status
    assert result == {"SK_ID_CURR": 102592, "prediction": 1}
    assert len(calls) == 1


def test_predict_batch_uses_one_grouped_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def fake_predict(data: object) -> list[int]:
        calls.append(data)
        return [0, 1]

    monkeypatch.setattr(
        gradio_app, "scoring_model", SimpleNamespace(predict=fake_predict)
    )
    records = gradio_app.load_fixture_text("aggregated_batch.json")

    status, result = gradio_app.predict_batch(records)

    assert status == "### 2 prédiction(s) terminée(s)"
    assert result["prediction"].tolist() == [0, 1]
    assert len(calls) == 1


def test_predictions_return_readable_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_predict(data: object) -> list[int]:
        raise ValueError("Donnée invalide")

    monkeypatch.setattr(
        gradio_app, "scoring_model", SimpleNamespace(predict=fake_predict)
    )
    record = gradio_app.load_fixture_text("aggregated_record.json")
    records = gradio_app.load_fixture_text("aggregated_batch.json")

    single_status, single_result = gradio_app.predict_single(record)
    batch_status, batch_result = gradio_app.predict_batch(records)

    assert "Donnée invalide" in single_status
    assert single_result is None
    assert "Donnée invalide" in batch_status
    assert batch_result.empty


def test_create_interface_builds_gradio_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_gradio = MagicMock()
    demo = MagicMock()
    fake_gradio.Blocks.return_value.__enter__.return_value = demo
    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)

    interface = gradio_app.create_interface()

    assert interface is demo
    fake_gradio.Blocks.assert_called_once()
    assert fake_gradio.Tab.call_count == 2
