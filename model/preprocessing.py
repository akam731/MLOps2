# Class de prétraitement des données

# Importations
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class AggregatedRecord(BaseModel):
    """Décrit et valide un client agrégé."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    SK_ID_CURR: int = Field(gt=0)
    CODE_GENDER: Literal["F", "M"]
    FLAG_OWN_CAR: Literal["Y", "N"]
    FLAG_OWN_REALTY: Literal["Y", "N"]
    AMT_INCOME_TOTAL: float = Field(gt=0)
    AMT_CREDIT: float = Field(gt=0)
    AMT_ANNUITY: float
    AMT_GOODS_PRICE: float
    DAYS_BIRTH: float = Field(ge=-36_525, le=-6_570)
    NAME_EDUCATION_TYPE: Literal[
        "Lower secondary",
        "Secondary / secondary special",
        "Incomplete higher",
        "Higher education",
        "Academic degree",
    ]
    WEEKDAY_APPR_PROCESS_START: Literal[
        "MONDAY",
        "TUESDAY",
        "WEDNESDAY",
        "THURSDAY",
        "FRIDAY",
        "SATURDAY",
        "SUNDAY",
    ]
    NAME_TYPE_SUITE: str
    OCCUPATION_TYPE: str
    ORGANIZATION_TYPE: str
    NAME_INCOME_TYPE: str
    WALLSMATERIAL_MODE: str
    NAME_FAMILY_STATUS: str
    NAME_HOUSING_TYPE: str
    TARGET: int | None = None


class Preprocessing:
    """Transforme les données pour coller à celles attendues par le modèle."""

    _ONE_HOT_COLUMNS = (
        "NAME_TYPE_SUITE",
        "OCCUPATION_TYPE",
        "ORGANIZATION_TYPE",
        "NAME_INCOME_TYPE",
        "WALLSMATERIAL_MODE",
        "NAME_FAMILY_STATUS",
        "NAME_HOUSING_TYPE",
    )
    _DAY_ORDER = {
        "MONDAY": 0,
        "TUESDAY": 1,
        "WEDNESDAY": 2,
        "THURSDAY": 3,
        "FRIDAY": 4,
        "SATURDAY": 5,
        "SUNDAY": 6,
    }
    _EDUCATION_ORDER = {
        "Lower secondary": 0,
        "Secondary / secondary special": 1,
        "Incomplete higher": 2,
        "Higher education": 3,
        "Academic degree": 4,
    }
    _OCCUPATION_GROUPS = {
        "Laborers": "Manual",
        "Low-skill Laborers": "Manual",
        "Drivers": "Manual",
        "Cleaning staff": "Manual",
        "Cooking staff": "Manual",
        "Sales staff": "Service_Sales",
        "Private service staff": "Service_Sales",
        "Waiters/barmen staff": "Service_Sales",
        "Realty agents": "Service_Sales",
        "Core staff": "Office",
        "Secretaries": "Office",
        "Accountants": "Office",
        "HR staff": "Office",
        "Managers": "Highly_Qualified",
        "High skill tech staff": "Highly_Qualified",
        "IT staff": "Highly_Qualified",
        "Medicine staff": "Medicine",
        "Security staff": "Security",
    }
    _INCOME_GROUPS = {
        "Working": "Active",
        "Commercial associate": "Active",
        "State servant": "Active",
        "Businessman": "Active",
        "Pensioner": "Pensioner",
        "Unemployed": "Not_working",
        "Student": "Not_working",
        "Maternity leave": "Not_working",
    }
    _WALL_GROUPS = {
        "Stone, brick": "Masonry",
        "Block": "Masonry",
        "Panel": "Panel",
        "Wooden": "Wood",
        "Mixed": "Other",
        "Monolithic": "Other",
        "Others": "Other",
    }
    _SUITE_GROUPS = {
        "Unaccompanied": "Unaccompanied",
        "Family": "Family",
        "Spouse, partner": "Family",
        "Children": "Family",
        "Group of people": "Other",
        "Other_A": "Other",
        "Other_B": "Other",
    }

    def __init__(self, expected_columns: Sequence[str]) -> None:
        """Enregistre les colonnes attendues par le modèle."""
        self.expected_columns = list(expected_columns)
        if not self.expected_columns:
            raise ValueError("Le modèle n'expose aucune variable d'entrée")
        if len(self.expected_columns) != len(set(self.expected_columns)):
            raise ValueError("Les noms des variables d'entrée du modèle ne sont pas uniques")

    def transform(self, data: Any) -> pd.DataFrame:
        """Exécute toutes les étapes du prétraitement."""
        features = self._validate(data)
        self._check_required_columns(features)
        self._raise_for_missing_values(features)
        features = self._clean(features)
        self._raise_for_missing_values(features)
        features = self._create_business_features(features)
        features = self._encode(features)
        features = self._sanitize_columns(features)
        features = features.drop(columns=["SK_ID_CURR", "TARGET"], errors="ignore")
        features = features.reindex(columns=self.expected_columns)
        self._raise_for_missing_values(features, ignore_target=False)

        invalid_columns: list[str] = []
        for column in features.columns:
            original = features[column]
            converted = pd.to_numeric(original, errors="coerce")
            invalid = original.notna() & converted.isna()
            if invalid.any():
                invalid_columns.append(column)
            features[column] = converted

        if invalid_columns:
            names = ", ".join(invalid_columns)
            raise ValueError(f"Valeurs non numériques après le prétraitement : {names}")
        features = features.replace([np.inf, -np.inf], np.nan)
        self._raise_for_missing_values(features, ignore_target=False)
        return features

    @staticmethod
    def _records(data: Any) -> list[dict[str, Any]]:
        """Transforme les entrées en une liste de clients."""
        if isinstance(data, pd.DataFrame):
            if not data.columns.is_unique:
                raise ValueError("Les noms des colonnes d'entrée doivent être uniques")
            records = data.to_dict(orient="records")
        elif isinstance(data, BaseModel):
            records = [data.model_dump()]
        elif isinstance(data, Mapping):
            records = [dict(data)]
        elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            records = [
                item.model_dump() if isinstance(item, BaseModel) else dict(item)
                for item in data
            ]
        else:
            raise TypeError(
                "Un enregistrement, une liste d'enregistrements ou un DataFrame est attendu"
            )
        if not records:
            raise ValueError("Au moins un enregistrement agrégé est nécessaire")
        return records

    def _validate(self, data: Any) -> pd.DataFrame:
        """Valide chaque client avec Pydantic."""
        validated = [
            AggregatedRecord.model_validate(record) for record in self._records(data)
        ]
        return pd.DataFrame([record.model_dump() for record in validated])

    def _required_source_columns(self) -> set[str]:
        """Liste les colonnes nécessaires avant l'encodage."""
        one_hot_prefixes = tuple(
            f"{column}_" for column in self._ONE_HOT_COLUMNS
        )
        required = {
            column
            for column in self.expected_columns
            if not column.startswith(("FE_", "DAY_", *one_hot_prefixes))
        }
        required.update(self._ONE_HOT_COLUMNS)
        required.update({"SK_ID_CURR", "WEEKDAY_APPR_PROCESS_START"})
        return required

    def _check_required_columns(self, features: pd.DataFrame) -> None:
        """Refuse les colonnes nécessaires absentes."""
        normalized = [self._sanitize_name(column) for column in features.columns]
        if len(normalized) != len(set(normalized)):
            raise ValueError("Les noms des colonnes d'entrée ne sont pas uniques")

        missing = sorted(self._required_source_columns() - set(normalized))
        if missing:
            names = ", ".join(missing)
            raise ValueError(f"Colonnes obligatoires manquantes : {names}")

    @staticmethod
    def _raise_for_missing_values(
        features: pd.DataFrame,
        *,
        ignore_target: bool = True,
    ) -> None:
        """Refuse les valeurs manquantes et indique leur emplacement."""
        checked = features.drop(
            columns=["TARGET"] if ignore_target else [], errors="ignore"
        )
        missing = checked.isna()
        text_columns = checked.select_dtypes(
            include=["object", "string", "category"]
        ).columns
        for column in text_columns:
            normalized = checked[column].astype("string").str.strip()
            missing[column] = missing[column] | normalized.isin(["", "XNA"])

        locations: list[str] = []
        for index in checked.index:
            columns = missing.columns[missing.loc[index]].tolist()
            if columns:
                locations.append(f"ligne {index} : {', '.join(columns)}")

        if locations:
            raise ValueError(
                "Valeurs manquantes détectées : " + " ; ".join(locations)
            )

    @staticmethod
    def _clean(features: pd.DataFrame) -> pd.DataFrame:
        """Normalise les valeurs spéciales et retire les colonnes inutiles."""
        cleaned = features.copy()
        numeric_columns = cleaned.select_dtypes(include="number").columns
        cleaned[numeric_columns] = cleaned[numeric_columns].replace(
            [np.inf, -np.inf], np.nan
        )
        text_columns = cleaned.select_dtypes(
            include=["object", "string", "category"]
        ).columns
        cleaned[text_columns] = cleaned[text_columns].replace("XNA", pd.NA)
        date_sum_columns = [
            column
            for column in cleaned.columns
            if "DAYS_" in column and column.endswith("_SUM")
        ]
        cleaned = cleaned.drop(
            columns=[*date_sum_columns, "SK_ID_BUREAU_COUNT"], errors="ignore"
        )
        date_columns = [
            column
            for column in cleaned.columns
            if "DAYS_" in column and pd.api.types.is_numeric_dtype(cleaned[column])
        ]
        for column in date_columns:
            cleaned.loc[cleaned[column].ge(365_243), column] = np.nan
        return cleaned

    @staticmethod
    def _numeric(features: pd.DataFrame, column: str) -> pd.Series:
        """Convertit une colonne obligatoire en nombres."""
        if column not in features.columns:
            raise ValueError(f"Colonne obligatoire manquante : {column}")
        converted = pd.to_numeric(features[column], errors="coerce")
        if converted.isna().any():
            raise ValueError(f"Valeur numérique invalide dans la colonne {column}")
        return converted

    @staticmethod
    def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
        """Effectue une division sans division par zéro."""
        numerator = pd.to_numeric(numerator, errors="coerce").fillna(0)
        denominator = pd.to_numeric(denominator, errors="coerce").fillna(0)
        result = np.zeros(len(numerator), dtype="float64")
        mask = denominator.gt(0)
        result[mask] = numerator[mask] / denominator[mask]
        return pd.Series(result, index=numerator.index)

    def _create_business_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Crée les neuf variables métier."""
        result = features.copy()

        def number(column: str) -> pd.Series:
            """Lit une colonne numérique obligatoire."""
            return self._numeric(result, column)

        result["FE_TOTAL_CREDIT_EXPOSURE"] = (
            number("AMT_CREDIT")
            + number("CREDIT_SUM")
            + number("PREV_AMT_CREDIT_SUM")
            + number("BALANCE_SUM")
        )
        result["FE_TOTAL_CREDIT_TO_INCOME"] = self._safe_divide(
            result["FE_TOTAL_CREDIT_EXPOSURE"], number("AMT_INCOME_TOTAL")
        )
        total_debt = (
            number("DEBT_SUM").clip(lower=0)
            + number("BALANCE_MEAN").clip(lower=0)
            + number("PAYMENT_DIFF_SUM").clip(lower=0)
        )
        result["FE_DEBT_PRESSURE"] = self._safe_divide(
            total_debt, number("AMT_INCOME_TOTAL")
        )
        result["FE_PAYMENT_RELIABILITY"] = self._safe_divide(
            number("PAYMENT_SUM"), number("INSTALMENT_SUM")
        ).clip(upper=2)
        incidents = (
            number("LATE_PAYMENT_COUNT")
            + number("POS_DPD_MONTHS")
            + number("POS_DPD_DEF_MONTHS")
        )
        observations = (
            number("NB_INSTALLMENTS")
            + number("POS_MONTHS_COUNT")
            + number("MONTHS_BALANCE_COUNT")
        )
        result["FE_GLOBAL_LATE_RATE"] = self._safe_divide(
            incidents, observations
        ).clip(upper=1)
        result["FE_TOTAL_CREDIT_HISTORY"] = (
            number("NB_CREDITS")
            + number("NB_POS_CREDITS")
            + number("PREV_APPLICATION_COUNT")
        )
        result["FE_PREV_APPROVAL_RATE"] = self._safe_divide(
            number("PREV_NAME_CONTRACT_STATUS_APPROVED"),
            number("PREV_APPLICATION_COUNT"),
        ).clip(upper=1)
        result["FE_CARD_UTILIZATION"] = self._safe_divide(
            number("BALANCE_MEAN").clip(lower=0), number("CREDIT_LIMIT_MEAN")
        ).clip(upper=5)
        external_scores = pd.concat(
            [
                number("EXT_SOURCE_1"),
                number("EXT_SOURCE_2"),
                number("EXT_SOURCE_3"),
            ],
            axis=1,
        )
        result["FE_EXT_SOURCE_MEAN"] = external_scores.mean(axis=1)
        return result

    @staticmethod
    def _group_organization(value: Any) -> Any:
        """Regroupe les sous-types d'organisation."""
        if not isinstance(value, str):
            return value
        for prefix, group in (
            ("Industry:", "Industry"),
            ("Trade:", "Trade"),
            ("Transport:", "Transport"),
            ("Business Entity Type", "Business Entity"),
        ):
            if value.startswith(prefix):
                return group
        return value

    def _encode(self, features: pd.DataFrame) -> pd.DataFrame:
        """Encode les variables pour le modèle."""
        encoded = features.copy()
        encoded["FLAG_OWN_REALTY"] = encoded["FLAG_OWN_REALTY"].eq("Y").astype(int)
        encoded["CODE_GENDER"] = encoded["CODE_GENDER"].eq("F").astype(int)
        encoded["FLAG_OWN_CAR"] = encoded["FLAG_OWN_CAR"].eq("Y").astype(int)
        day = encoded.pop("WEEKDAY_APPR_PROCESS_START").map(self._DAY_ORDER)
        angle = 2 * np.pi * day / 7
        encoded["DAY_SIN"] = np.sin(angle)
        encoded["DAY_COS"] = np.cos(angle)
        encoded["NAME_EDUCATION_TYPE"] = encoded["NAME_EDUCATION_TYPE"].map(
            self._EDUCATION_ORDER
        )
        encoded["NAME_TYPE_SUITE"] = encoded["NAME_TYPE_SUITE"].replace(
            self._SUITE_GROUPS
        )
        encoded["OCCUPATION_TYPE"] = encoded["OCCUPATION_TYPE"].replace(
            self._OCCUPATION_GROUPS
        )
        encoded["ORGANIZATION_TYPE"] = encoded["ORGANIZATION_TYPE"].apply(
            self._group_organization
        )
        encoded["NAME_INCOME_TYPE"] = encoded["NAME_INCOME_TYPE"].replace(
            self._INCOME_GROUPS
        )
        encoded["WALLSMATERIAL_MODE"] = encoded["WALLSMATERIAL_MODE"].replace(
            self._WALL_GROUPS
        )
        for column in self._ONE_HOT_COLUMNS:
            encoded = self._one_hot_to_model_schema(encoded, column)
        return encoded

    def _one_hot_to_model_schema(
        self, features: pd.DataFrame, column: str
    ) -> pd.DataFrame:
        """Encode une catégorie selon le schéma du modèle."""
        values = features.pop(column)
        expected = {
            feature
            for feature in self.expected_columns
            if feature.startswith(f"{column}_")
        }
        fallback = f"{column}_Other"
        for feature in expected:
            features[feature] = 0
        for index, value in values.items():
            candidate = fallback if pd.isna(value) else self._sanitize_name(
                f"{column}_{value}"
            )
            if candidate not in expected and fallback in expected:
                candidate = fallback
            if candidate in expected:
                features.at[index, candidate] = 1
        return features

    @staticmethod
    def _sanitize_name(value: str) -> str:
        """Nettoie un nom de colonne pour LightGBM."""
        value = re.sub(r'[\[\]{},":]', "_", str(value))
        value = re.sub(r"[^a-zA-Z0-9_]", "_", value)
        return re.sub(r"_+", "_", value).strip("_")

    def _sanitize_columns(self, features: pd.DataFrame) -> pd.DataFrame:
        """Nettoie tous les noms de colonnes."""
        sanitized = features.copy()
        sanitized.columns = [self._sanitize_name(column) for column in sanitized]
        if not sanitized.columns.is_unique:
            raise ValueError("La normalisation a produit des noms de colonnes dupliqués")
        return sanitized


__all__ = ["AggregatedRecord", "Preprocessing"]
