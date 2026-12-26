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
    _BUSINESS_NUMERIC_COLUMNS = (
        "AMT_CREDIT",
        "CREDIT_SUM",
        "PREV_AMT_CREDIT_SUM",
        "BALANCE_SUM",
        "AMT_INCOME_TOTAL",
        "DEBT_SUM",
        "BALANCE_MEAN",
        "PAYMENT_DIFF_SUM",
        "PAYMENT_SUM",
        "INSTALMENT_SUM",
        "LATE_PAYMENT_COUNT",
        "POS_DPD_MONTHS",
        "POS_DPD_DEF_MONTHS",
        "NB_INSTALLMENTS",
        "POS_MONTHS_COUNT",
        "MONTHS_BALANCE_COUNT",
        "NB_CREDITS",
        "NB_POS_CREDITS",
        "PREV_APPLICATION_COUNT",
        "PREV_NAME_CONTRACT_STATUS_APPROVED",
        "CREDIT_LIMIT_MEAN",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
    )

    def __init__(self, expected_columns: Sequence[str]) -> None:
        """Enregistre les colonnes attendues par le modèle."""
        self.expected_columns = list(expected_columns)
        if not self.expected_columns:
            raise ValueError("Le modèle n'expose aucune variable d'entrée")
        if len(self.expected_columns) != len(set(self.expected_columns)):
            raise ValueError("Les noms des variables d'entrée du modèle ne sont pas uniques")
        # Mémorise le schéma one-hot pour ne pas le recalculer à chaque client.
        self._one_hot_schema = {
            column: tuple(
                feature
                for feature in self.expected_columns
                if feature.startswith(f"{column}_")
            )
            for column in self._ONE_HOT_COLUMNS
        }

    def transform(self, data: Any) -> pd.DataFrame:
        """Exécute toutes les étapes du prétraitement."""
        features = self._validate(data)
        self._check_required_columns(features)
        features = self._clean(features)
        self._raise_for_missing_values(features)
        features = self._create_business_features(features)
        features = self._encode(features)
        features = self._sanitize_columns(features)
        features = features.drop(columns=["SK_ID_CURR", "TARGET"], errors="ignore")
        features = features.reindex(columns=self.expected_columns)

        # Convertit uniquement les rares colonnes qui ne sont pas déjà numériques.
        non_numeric_columns = features.select_dtypes(exclude="number").columns
        if len(non_numeric_columns):
            original = features[non_numeric_columns]
            converted = original.apply(pd.to_numeric, errors="coerce")
            invalid = original.notna() & converted.isna()
            invalid_columns = invalid.columns[invalid.any(axis=0)].tolist()
            if invalid_columns:
                names = ", ".join(invalid_columns)
                raise ValueError(
                    f"Valeurs non numériques après le prétraitement : {names}"
                )
            features = pd.concat(
                [features.drop(columns=non_numeric_columns), converted], axis=1
            ).reindex(columns=self.expected_columns)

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
        """Valide chaque client et harmonise les clés avant de regrouper les lignes."""
        rows = []
        for record in self._records(data):
            validated = AggregatedRecord.model_validate(record).model_dump()
            normalized = {self._sanitize_name(key): value for key, value in validated.items()}
            if len(normalized) != len(validated):
                raise ValueError("Les noms de colonnes d'entrée ne sont pas uniques")
            rows.append(normalized)
        return pd.DataFrame(rows)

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
        checked = (
            features.drop(columns=["TARGET"])
            if ignore_target and "TARGET" in features.columns
            else features
        )
        missing = checked.isna()
        text_columns = checked.select_dtypes(
            include=["object", "string", "category"]
        ).columns
        for column in text_columns:
            normalized = checked[column].astype("string").str.strip()
            missing[column] = missing[column] | normalized.isin(["", "XNA"])

        locations: list[str] = []
        # Parcourt uniquement les lignes qui contiennent une erreur.
        invalid_rows = missing.index[missing.any(axis=1)]
        for index in invalid_rows:
            columns = missing.columns[missing.loc[index]].tolist()
            locations.append(f"ligne {index} : {', '.join(columns)}")

        if locations:
            raise ValueError(
                "Valeurs manquantes détectées : " + " ; ".join(locations)
            )

    @staticmethod
    def _clean(features: pd.DataFrame) -> pd.DataFrame:
        """Normalise les valeurs spéciales et retire les colonnes inutiles."""
        cleaned = features.copy()
        # Remplace les valeurs spéciales sans réinsérer chaque colonne.
        cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)
        cleaned.replace("XNA", pd.NA, inplace=True)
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
        if date_columns:
            # Reconstruit les dates en un seul bloc pour éviter la fragmentation.
            dates = cleaned[date_columns]
            dates = dates.mask(dates.ge(365_243))
            cleaned = pd.concat(
                [cleaned.drop(columns=date_columns), dates], axis=1
            ).reindex(columns=cleaned.columns)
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
        numerator_values = pd.to_numeric(
            numerator, errors="coerce"
        ).fillna(0).to_numpy(dtype="float64")
        denominator_values = pd.to_numeric(
            denominator, errors="coerce"
        ).fillna(0).to_numpy(dtype="float64")
        result = np.zeros(len(numerator_values), dtype="float64")
        np.divide(
            numerator_values,
            denominator_values,
            out=result,
            where=denominator_values > 0,
        )
        return pd.Series(result, index=numerator.index)

    def _create_business_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Crée les neuf variables métier."""
        missing_columns = [
            column
            for column in self._BUSINESS_NUMERIC_COLUMNS
            if column not in features.columns
        ]
        if missing_columns:
            raise ValueError(f"Colonne obligatoire manquante : {missing_columns[0]}")

        # Convertit seulement les colonnes métier qui ne sont pas déjà numériques.
        numeric = features.loc[:, self._BUSINESS_NUMERIC_COLUMNS].copy()
        non_numeric_columns = numeric.select_dtypes(exclude="number").columns
        if len(non_numeric_columns):
            numeric[non_numeric_columns] = numeric[non_numeric_columns].apply(
                pd.to_numeric, errors="coerce"
            )
        invalid_columns = numeric.columns[numeric.isna().any(axis=0)].tolist()
        if invalid_columns:
            raise ValueError(
                f"Valeur numérique invalide dans la colonne {invalid_columns[0]}"
            )

        total_credit_exposure = (
            numeric["AMT_CREDIT"]
            + numeric["CREDIT_SUM"]
            + numeric["PREV_AMT_CREDIT_SUM"]
            + numeric["BALANCE_SUM"]
        )
        total_debt = (
            numeric["DEBT_SUM"].clip(lower=0)
            + numeric["BALANCE_MEAN"].clip(lower=0)
            + numeric["PAYMENT_DIFF_SUM"].clip(lower=0)
        )
        incidents = (
            numeric["LATE_PAYMENT_COUNT"]
            + numeric["POS_DPD_MONTHS"]
            + numeric["POS_DPD_DEF_MONTHS"]
        )
        observations = (
            numeric["NB_INSTALLMENTS"]
            + numeric["POS_MONTHS_COUNT"]
            + numeric["MONTHS_BALANCE_COUNT"]
        )
        business_features = pd.DataFrame(
            {
                "FE_TOTAL_CREDIT_EXPOSURE": total_credit_exposure,
                "FE_TOTAL_CREDIT_TO_INCOME": self._safe_divide(
                    total_credit_exposure, numeric["AMT_INCOME_TOTAL"]
                ),
                "FE_DEBT_PRESSURE": self._safe_divide(
                    total_debt, numeric["AMT_INCOME_TOTAL"]
                ),
                "FE_PAYMENT_RELIABILITY": self._safe_divide(
                    numeric["PAYMENT_SUM"], numeric["INSTALMENT_SUM"]
                ).clip(upper=2),
                "FE_GLOBAL_LATE_RATE": self._safe_divide(
                    incidents, observations
                ).clip(upper=1),
                "FE_TOTAL_CREDIT_HISTORY": (
                    numeric["NB_CREDITS"]
                    + numeric["NB_POS_CREDITS"]
                    + numeric["PREV_APPLICATION_COUNT"]
                ),
                "FE_PREV_APPROVAL_RATE": self._safe_divide(
                    numeric["PREV_NAME_CONTRACT_STATUS_APPROVED"],
                    numeric["PREV_APPLICATION_COUNT"],
                ).clip(upper=1),
                "FE_CARD_UTILIZATION": self._safe_divide(
                    numeric["BALANCE_MEAN"].clip(lower=0),
                    numeric["CREDIT_LIMIT_MEAN"],
                ).clip(upper=5),
                "FE_EXT_SOURCE_MEAN": numeric[
                    ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
                ].mean(axis=1),
            },
            index=features.index,
        )
        return pd.concat([features, business_features], axis=1)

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
        # Regroupe les catégories avec map pour éviter les replace répétés.
        for column, groups in (
            ("NAME_TYPE_SUITE", self._SUITE_GROUPS),
            ("OCCUPATION_TYPE", self._OCCUPATION_GROUPS),
            ("NAME_INCOME_TYPE", self._INCOME_GROUPS),
            ("WALLSMATERIAL_MODE", self._WALL_GROUPS),
        ):
            original = encoded[column]
            encoded[column] = original.map(groups).fillna(original)

        # Regroupe les organisations par préfixe sans parcourir les lignes en Python.
        organization = encoded["ORGANIZATION_TYPE"]
        for prefix, group in (
            ("Industry:", "Industry"),
            ("Trade:", "Trade"),
            ("Transport:", "Transport"),
            ("Business Entity Type", "Business Entity"),
        ):
            organization = organization.mask(
                organization.str.startswith(prefix, na=False), group
            )
        encoded["ORGANIZATION_TYPE"] = organization
        for column in self._ONE_HOT_COLUMNS:
            encoded = self._one_hot_to_model_schema(encoded, column)
        return encoded

    def _one_hot_to_model_schema(
        self, features: pd.DataFrame, column: str
    ) -> pd.DataFrame:
        """Encode une catégorie selon le schéma du modèle."""
        values = features.pop(column)
        expected = self._one_hot_schema[column]
        fallback = f"{column}_Other"
        expected_set = set(expected)

        # Transforme les valeurs en noms de colonnes attendus par le modèle.
        candidates = values.map(
            lambda value: fallback
            if pd.isna(value)
            else self._sanitize_name(f"{column}_{value}")
        )
        if fallback in expected_set:
            candidates = candidates.where(candidates.isin(expected_set), fallback)

        # Crée toutes les colonnes one-hot en un seul bloc.
        positions = candidates.map(
            {feature: position for position, feature in enumerate(expected)}
        )
        matrix = np.zeros((len(values), len(expected)), dtype="int64")
        valid = positions.notna().to_numpy()
        if valid.any():
            matrix[
                np.flatnonzero(valid),
                positions.loc[valid].astype(int).to_numpy(),
            ] = 1
        one_hot = pd.DataFrame(matrix, index=features.index, columns=expected)
        return pd.concat([features, one_hot], axis=1)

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
