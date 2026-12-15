"""Charge le modèle de scoring et prédit à partir de données agrégées."""

from pathlib import Path
from threading import Lock
from typing import Any

import joblib

from model.preprocessing import Preprocessing

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


class Model:
    """Charge le modèle sérialisé uniquement lors de sa première utilisation."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self._estimator: Any | None = None
        self._preprocessing: Preprocessing | None = None
        self._estimator_lock = Lock()

    @property
    def estimator(self) -> Any:
        """Charge le modèle au premier appel sans ralentir le démarrage de l'API."""
        with self._estimator_lock:
            if self._estimator is None:
                self._estimator = joblib.load(self.model_path)
            return self._estimator

    @property
    def feature_names(self) -> list[str]:
        """Retourne les colonnes d'entrée du modèle dans l'ordre attendu."""
        estimator = self.estimator
        if hasattr(estimator, "feature_names_in_"):
            return list(estimator.feature_names_in_)
        return list(estimator.named_steps["model"].feature_name_)

    @property
    def preprocessing(self) -> Preprocessing:
        """Construit le préprocesseur à partir du schéma enregistré dans le modèle."""
        if self._preprocessing is None:
            self._preprocessing = Preprocessing(self.feature_names)
        return self._preprocessing

    def predict(self, aggregated_features: Any) -> Any:
        """Valide et prétraite les données agrégées avant la prédiction."""
        features = self.preprocessing.transform(aggregated_features)
        return self.estimator.predict(features)

    def predict_with_scores(self, aggregated_features: Any) -> tuple[Any, Any]:
        """Retourne les classes et les probabilités de la classe positive."""
        features = self.preprocessing.transform(aggregated_features)
        estimator = self.estimator
        probabilities = estimator.predict_proba(features)
        positive_index = list(estimator.classes_).index(1)
        classes = estimator.classes_[probabilities.argmax(axis=1)]
        return classes, probabilities[:, positive_index]
