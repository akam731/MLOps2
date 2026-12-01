"""Expose une interface Gradio locale autour du modèle de scoring"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from model.model import Model

FIXTURES_PATH = Path(__file__).resolve().parent / "tests" / "fixtures"

# Cette instance unique conserve le modèle pendant toute l'exécution de Gradio
scoring_model = Model()


def load_fixture_text(filename: str) -> str:
    """Charge une fixture et retourne son contenu JSON"""
    return (FIXTURES_PATH / filename).read_text(encoding="utf-8")


def _uploaded_path(uploaded_file: Any) -> Path | None:
    """Récupère le chemin transmis par le composant de fichier"""
    if uploaded_file is None:
        return None
    if isinstance(uploaded_file, (str, Path)):
        return Path(uploaded_file)
    name = getattr(uploaded_file, "name", None)
    if name:
        return Path(name)
    raise TypeError("Le fichier transmis est invalide")


def _read_file(path: Path) -> Any:
    """Lit un fichier JSON ou CSV"""
    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix == ".csv":
        return pd.read_csv(path).to_dict(orient="records")
    raise ValueError("Seuls les fichiers JSON et CSV sont acceptés")


def _validate_shape(data: Any, *, batch: bool) -> dict[str, Any] | list[dict[str, Any]]:
    """Vérifie la forme simple ou batch des données"""
    if batch:
        if not isinstance(data, list) or not data:
            raise ValueError("Le batch doit être une liste JSON non vide")
        if not all(isinstance(record, Mapping) for record in data):
            raise ValueError("Chaque élément du batch doit être un objet JSON")
        return [dict(record) for record in data]
    if isinstance(data, list):
        if len(data) != 1:
            raise ValueError("La prédiction simple attend exactement une ligne")
        data = data[0]
    if not isinstance(data, Mapping):
        raise ValueError("La prédiction simple attend un objet JSON")
    return dict(data)


def _read_input(
    json_text: str | None,
    uploaded_file: Any,
    *,
    batch: bool,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Lit les données depuis le texte ou le fichier choisi"""
    path = _uploaded_path(uploaded_file)
    if path is not None:
        data = _read_file(path)
    elif json_text and json_text.strip():
        data = json.loads(json_text)
    else:
        raise ValueError("Ajoutez du JSON ou sélectionnez un fichier")
    return _validate_shape(data, batch=batch)


def predict_single(
    json_text: str | None,
    uploaded_file: Any = None,
) -> tuple[str, dict[str, int] | None]:
    """Prédit le risque d'un seul client"""
    try:
        record = _read_input(json_text, uploaded_file, batch=False)
        prediction = int(scoring_model.predict(record)[0])
        client_id = int(record["SK_ID_CURR"])
        return (
            f"### Prédiction terminée pour le client {client_id}",
            {"SK_ID_CURR": client_id, "prediction": prediction},
        )
    except Exception as error:
        return f"### Erreur\n\n{error}", None


def predict_batch(
    json_text: str | None,
    uploaded_file: Any = None,
) -> tuple[str, pd.DataFrame]:
    """Prédit le risque d'une liste de clients"""
    try:
        records = _read_input(json_text, uploaded_file, batch=True)
        predictions = scoring_model.predict(records)
        result = pd.DataFrame(
            {
                "SK_ID_CURR": [int(record["SK_ID_CURR"]) for record in records],
                "prediction": [int(prediction) for prediction in predictions],
            }
        )
        return f"### {len(result)} prédiction(s) terminée(s)", result
    except Exception as error:
        empty_result = pd.DataFrame(columns=["SK_ID_CURR", "prediction"])
        return f"### Erreur\n\n{error}", empty_result


def create_interface() -> Any:
    """Construit l'interface Gradio locale"""
    import gradio as gr

    with gr.Blocks(title="Test local du modèle de scoring") as demo:
        gr.Markdown(
            "# Modèle de scoring — interface locale\n"
            "Cette interface utilise directement le modèle et son prétraitement, "
            "sans appeler FastAPI."
        )

        with gr.Tabs():
            with gr.Tab("Client unique"):
                single_json = gr.Code(
                    label="Client agrégé au format JSON",
                    language="json",
                    lines=18,
                )
                single_file = gr.File(
                    label="Ou importer un fichier JSON/CSV contenant une ligne",
                    file_types=[".json", ".csv"],
                    type="filepath",
                )
                with gr.Row():
                    single_fixture = gr.Button("Charger la fixture simple")
                    single_predict = gr.Button("Prédire", variant="primary")
                single_status = gr.Markdown()
                single_result = gr.JSON(label="Résultat")
                gr.ClearButton(
                    [single_json, single_file, single_status, single_result]
                )

                single_fixture.click(
                    fn=lambda: load_fixture_text("aggregated_record.json"),
                    outputs=single_json,
                )
                single_predict.click(
                    fn=predict_single,
                    inputs=[single_json, single_file],
                    outputs=[single_status, single_result],
                )

            with gr.Tab("Batch"):
                batch_json = gr.Code(
                    label="Liste de clients agrégés au format JSON",
                    language="json",
                    lines=18,
                )
                batch_file = gr.File(
                    label="Ou importer un fichier JSON/CSV contenant plusieurs lignes",
                    file_types=[".json", ".csv"],
                    type="filepath",
                )
                with gr.Row():
                    batch_fixture = gr.Button("Charger la fixture batch")
                    batch_predict = gr.Button("Prédire le batch", variant="primary")
                batch_status = gr.Markdown()
                batch_result = gr.Dataframe(
                    headers=["SK_ID_CURR", "prediction"],
                    interactive=False,
                    label="Résultats",
                )
                gr.ClearButton([batch_json, batch_file, batch_status, batch_result])

                batch_fixture.click(
                    fn=lambda: load_fixture_text("aggregated_batch.json"),
                    outputs=batch_json,
                )
                batch_predict.click(
                    fn=predict_batch,
                    inputs=[batch_json, batch_file],
                    outputs=[batch_status, batch_result],
                )

    return demo


if __name__ == "__main__":
    """Lance l'interface"""
    create_interface().launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
    )