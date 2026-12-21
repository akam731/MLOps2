from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from model.model import DEFAULT_MODEL_PATH, Model
from model.preprocessing import AggregatedRecord, Preprocessing


@pytest.fixture(scope="module")
def loaded_model() -> Model:
    """Charge une seule fois le véritable modèle pour les tests d'intégration."""
    return Model(DEFAULT_MODEL_PATH)


@pytest.fixture(scope="module")
def preprocessor(loaded_model: Model) -> Preprocessing:
    return loaded_model.preprocessing


@pytest.fixture()
def valid_aggregated_record(loaded_model: Model) -> dict[str, object]:
    """Crée un enregistrement agrégé sans lire de fichier dans datas/."""
    one_hot_prefixes = (
        "NAME_TYPE_SUITE_",
        "OCCUPATION_TYPE_",
        "ORGANIZATION_TYPE_",
        "NAME_INCOME_TYPE_",
        "WALLSMATERIAL_MODE_",
        "NAME_FAMILY_STATUS_",
        "NAME_HOUSING_TYPE_",
    )
    record: dict[str, object] = {
        column: 0.0
        for column in loaded_model.feature_names
        if not column.startswith(("FE_", "DAY_", *one_hot_prefixes))
    }
    record.update(
        {
            "SK_ID_CURR": 100001,
            "CODE_GENDER": "F",
            "FLAG_OWN_CAR": "N",
            "FLAG_OWN_REALTY": "Y",
            "AMT_INCOME_TOTAL": 100_000.0,
            "AMT_CREDIT": 50_000.0,
            "AMT_ANNUITY": 5_000.0,
            "AMT_GOODS_PRICE": 45_000.0,
            "DAYS_BIRTH": -12_000,
            "NAME_EDUCATION_TYPE": "Higher education",
            "WEEKDAY_APPR_PROCESS_START": "MONDAY",
            "NAME_TYPE_SUITE": "Spouse, partner",
            "OCCUPATION_TYPE": "Laborers",
            "ORGANIZATION_TYPE": "Business Entity Type 3",
            "NAME_INCOME_TYPE": "Working",
            "WALLSMATERIAL_MODE": "Stone, brick",
            "NAME_FAMILY_STATUS": "Married",
            "NAME_HOUSING_TYPE": "House / apartment",
            "CREDIT_SUM": 20_000.0,
            "PREV_AMT_CREDIT_SUM": 10_000.0,
            "BALANCE_SUM": 5_000.0,
            "DEBT_SUM": 3_000.0,
            "BALANCE_MEAN": 1_000.0,
            "PAYMENT_DIFF_SUM": 500.0,
            "PAYMENT_SUM": 9_000.0,
            "INSTALMENT_SUM": 10_000.0,
            "LATE_PAYMENT_COUNT": 1,
            "POS_DPD_MONTHS": 1,
            "POS_DPD_DEF_MONTHS": 0,
            "NB_INSTALLMENTS": 10,
            "POS_MONTHS_COUNT": 5,
            "MONTHS_BALANCE_COUNT": 5,
            "NB_CREDITS": 2,
            "NB_POS_CREDITS": 1,
            "PREV_APPLICATION_COUNT": 2,
            "PREV_NAME_CONTRACT_STATUS_APPROVED": 1,
            "CREDIT_LIMIT_MEAN": 2_000.0,
            "EXT_SOURCE_1": 0.2,
            "EXT_SOURCE_2": 0.4,
            "EXT_SOURCE_3": 0.6,
        }
    )
    return record


def test_preprocessing_returns_exact_model_schema(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    features = preprocessor.transform(valid_aggregated_record)

    assert features.shape == (1, 364)
    assert features.columns.tolist() == preprocessor.expected_columns
    assert features.isna().sum().sum() == 0


def test_preprocessing_reproduces_business_features(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    features = preprocessor.transform(valid_aggregated_record).iloc[0]

    assert features["FE_TOTAL_CREDIT_EXPOSURE"] == pytest.approx(85_000.0)
    assert features["FE_TOTAL_CREDIT_TO_INCOME"] == pytest.approx(0.85)
    assert features["FE_DEBT_PRESSURE"] == pytest.approx(0.045)
    assert features["FE_PAYMENT_RELIABILITY"] == pytest.approx(0.9)
    assert features["FE_GLOBAL_LATE_RATE"] == pytest.approx(0.1)
    assert features["FE_TOTAL_CREDIT_HISTORY"] == pytest.approx(5)
    assert features["FE_PREV_APPROVAL_RATE"] == pytest.approx(0.5)
    assert features["FE_CARD_UTILIZATION"] == pytest.approx(0.5)
    assert features["FE_EXT_SOURCE_MEAN"] == pytest.approx(0.4)


def test_preprocessing_reproduces_encoding(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    features = preprocessor.transform(valid_aggregated_record).iloc[0]

    assert features["CODE_GENDER"] == 1
    assert features["FLAG_OWN_CAR"] == 0
    assert features["FLAG_OWN_REALTY"] == 1
    assert features["NAME_EDUCATION_TYPE"] == 3
    assert features["DAY_SIN"] == pytest.approx(0)
    assert features["DAY_COS"] == pytest.approx(1)
    assert features["NAME_TYPE_SUITE_Family"] == 1
    assert features["OCCUPATION_TYPE_Manual"] == 1
    assert features["ORGANIZATION_TYPE_Business_Entity"] == 1
    assert features["NAME_INCOME_TYPE_Active"] == 1
    assert features["WALLSMATERIAL_MODE_Masonry"] == 1
    assert features["NAME_FAMILY_STATUS_Married"] == 1
    assert features["NAME_HOUSING_TYPE_House_apartment"] == 1


def test_model_predicts_from_aggregated_record(
    loaded_model: Model,
    valid_aggregated_record: dict[str, object],
) -> None:
    prediction = loaded_model.predict(valid_aggregated_record)

    assert len(prediction) == 1
    assert prediction[0] in (0, 1)


def test_preprocessing_rejects_missing_required_field(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    valid_aggregated_record.pop("AMT_CREDIT")

    with pytest.raises(ValidationError):
        preprocessor.transform(valid_aggregated_record)


def test_preprocessing_rejects_missing_model_column(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    valid_aggregated_record.pop("CNT_CHILDREN")

    with pytest.raises(ValueError, match="CNT_CHILDREN"):
        preprocessor.transform(valid_aggregated_record)


@pytest.mark.parametrize("missing_value", [None, float("nan"), float("inf")])
def test_preprocessing_rejects_missing_numeric_value(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
    missing_value: object,
) -> None:
    valid_aggregated_record["EXT_SOURCE_1"] = missing_value

    with pytest.raises(ValueError, match="EXT_SOURCE_1"):
        preprocessor.transform(valid_aggregated_record)


@pytest.mark.parametrize("missing_value", ["", "   ", "XNA"])
def test_preprocessing_rejects_missing_text_value(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
    missing_value: str,
) -> None:
    valid_aggregated_record["OCCUPATION_TYPE"] = missing_value

    with pytest.raises(ValueError, match="OCCUPATION_TYPE"):
        preprocessor.transform(valid_aggregated_record)


def test_preprocessing_rejects_out_of_range_age(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    valid_aggregated_record["DAYS_BIRTH"] = -5

    with pytest.raises(ValidationError):
        preprocessor.transform(valid_aggregated_record)


def test_preprocessing_rejects_text_in_numeric_feature(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    valid_aggregated_record["CNT_CHILDREN"] = "not-a-number"

    with pytest.raises(ValueError, match="CNT_CHILDREN"):
        preprocessor.transform(valid_aggregated_record)


def test_preprocessing_converts_numeric_text_feature(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    """Vérifie qu'un nombre transmis en texte reste accepté."""
    valid_aggregated_record["CNT_CHILDREN"] = "2"

    features = preprocessor.transform(valid_aggregated_record)

    assert features.at[0, "CNT_CHILDREN"] == 2


def test_preprocessing_accepts_a_dataframe(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    result = preprocessor.transform(pd.DataFrame([valid_aggregated_record]))

    assert result.shape == (1, 364)


def test_model_raises_for_invalid_path(tmp_path: Path) -> None:
    model = Model(tmp_path / "missing-model.joblib")

    with pytest.raises(FileNotFoundError):
        model.predict({})


def test_model_uses_fallback_feature_names() -> None:
    model = Model("unused.joblib")
    model._estimator = SimpleNamespace(
        named_steps={"model": SimpleNamespace(feature_name_=["A", "B"])}
    )

    assert model.feature_names == ["A", "B"]


def test_model_reuses_loaded_objects(loaded_model: Model) -> None:
    assert loaded_model.estimator is loaded_model.estimator
    assert loaded_model.preprocessing is loaded_model.preprocessing


def test_model_loads_joblib_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que deux accès ne chargent le fichier qu'une seule fois."""
    estimator = SimpleNamespace()
    calls: list[Path] = []

    def fake_load(path: Path) -> SimpleNamespace:
        """Compte les chargements du modèle."""
        calls.append(path)
        return estimator

    monkeypatch.setattr("model.model.joblib.load", fake_load)
    model = Model("model/fake.joblib")

    assert model.estimator is estimator
    assert model.estimator is estimator
    assert calls == [Path("model/fake.joblib")]


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ([], "aucune variable"),
        (["A", "A"], "ne sont pas uniques"),
    ],
)
def test_preprocessing_rejects_invalid_model_schema(
    columns: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Preprocessing(columns)


def test_records_accepts_pydantic_and_mixed_sequence(
    valid_aggregated_record: dict[str, object],
) -> None:
    validated = AggregatedRecord.model_validate(valid_aggregated_record)

    assert Preprocessing._records(validated)[0]["SK_ID_CURR"] == 100001
    assert len(Preprocessing._records([validated, valid_aggregated_record])) == 2


def test_records_rejects_invalid_and_empty_inputs() -> None:
    with pytest.raises(TypeError, match="DataFrame est attendu"):
        Preprocessing._records("invalid")

    with pytest.raises(ValueError, match="Au moins un enregistrement"):
        Preprocessing._records([])


def test_records_rejects_duplicate_dataframe_columns() -> None:
    dataframe = pd.DataFrame([[1, 2]], columns=["A", "A"])

    with pytest.raises(ValueError, match="doivent être uniques"):
        Preprocessing._records(dataframe)


def test_preprocessing_rejects_columns_with_same_normalized_name(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    valid_aggregated_record["EXTRA-A"] = 1
    valid_aggregated_record["EXTRA A"] = 2

    with pytest.raises(ValueError, match="ne sont pas uniques"):
        preprocessor.transform(valid_aggregated_record)


def test_clean_normalizes_special_values_and_drops_columns() -> None:
    dataframe = pd.DataFrame(
        {
            "VALUE": [float("inf")],
            "TEXT": ["XNA"],
            "PREV_DAYS_TEST_SUM": [1],
            "SK_ID_BUREAU_COUNT": [1],
            "DAYS_EMPLOYED": [365_243],
            "KEEP": [1],
        }
    )

    cleaned = Preprocessing._clean(dataframe)

    assert pd.isna(cleaned.at[0, "VALUE"])
    assert pd.isna(cleaned.at[0, "TEXT"])
    assert pd.isna(cleaned.at[0, "DAYS_EMPLOYED"])
    assert "PREV_DAYS_TEST_SUM" not in cleaned
    assert "SK_ID_BUREAU_COUNT" not in cleaned
    assert cleaned.at[0, "KEEP"] == 1


def test_clean_accepts_dataframe_without_date_column() -> None:
    """Vérifie le nettoyage d'un tableau sans colonne de date."""
    cleaned = Preprocessing._clean(pd.DataFrame({"KEEP": [1]}))

    assert cleaned.at[0, "KEEP"] == 1


def test_numeric_rejects_missing_and_invalid_column() -> None:
    with pytest.raises(ValueError, match="Colonne obligatoire manquante"):
        Preprocessing._numeric(pd.DataFrame(), "VALUE")

    with pytest.raises(ValueError, match="Valeur numérique invalide"):
        Preprocessing._numeric(pd.DataFrame({"VALUE": ["invalid"]}), "VALUE")

    assert Preprocessing._numeric(
        pd.DataFrame({"VALUE": ["2"]}), "VALUE"
    ).tolist() == [2]


def test_business_features_reject_missing_and_invalid_values() -> None:
    """Vérifie les erreurs des colonnes utilisées par les variables métier."""
    values = {
        column: [1.0] for column in Preprocessing._BUSINESS_NUMERIC_COLUMNS
    }
    missing = pd.DataFrame(values).drop(columns=["AMT_CREDIT"])

    with pytest.raises(ValueError, match="AMT_CREDIT"):
        Preprocessing(["A"])._create_business_features(missing)

    invalid = pd.DataFrame(values)
    invalid["AMT_CREDIT"] = "invalid"

    with pytest.raises(ValueError, match="AMT_CREDIT"):
        Preprocessing(["A"])._create_business_features(invalid)


def test_safe_divide_returns_zero_for_zero_denominator() -> None:
    result = Preprocessing._safe_divide(
        pd.Series([2.0, 2.0]),
        pd.Series([2.0, 0.0]),
    )

    assert result.tolist() == [1.0, 0.0]


def test_group_organization_handles_non_text_and_unchanged_value() -> None:
    assert Preprocessing._group_organization(None) is None
    assert Preprocessing._group_organization("School") == "School"
    assert Preprocessing._group_organization("Trade: type 1") == "Trade"


def test_unknown_category_uses_other_when_available(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    valid_aggregated_record["NAME_TYPE_SUITE"] = "Unknown companion"

    features = preprocessor.transform(valid_aggregated_record)

    assert features.at[0, "NAME_TYPE_SUITE_Other"] == 1


def test_unknown_category_stays_zero_without_other(
    preprocessor: Preprocessing,
    valid_aggregated_record: dict[str, object],
) -> None:
    valid_aggregated_record["OCCUPATION_TYPE"] = "Unknown job"

    features = preprocessor.transform(valid_aggregated_record)
    occupation_columns = [
        column
        for column in features
        if column.startswith("OCCUPATION_TYPE_")
    ]

    assert features.loc[0, occupation_columns].sum() == 0


def test_one_hot_handles_missing_value_directly() -> None:
    preprocessor = Preprocessing(["NAME_TYPE_SUITE_Other"])
    dataframe = pd.DataFrame({"NAME_TYPE_SUITE": [None]})

    encoded = preprocessor._one_hot_to_model_schema(
        dataframe, "NAME_TYPE_SUITE"
    )

    assert encoded.at[0, "NAME_TYPE_SUITE_Other"] == 1


def test_sanitize_columns_rejects_duplicate_names() -> None:
    preprocessor = Preprocessing(["A"])
    dataframe = pd.DataFrame([[1, 2]], columns=["A-B", "A B"])

    with pytest.raises(ValueError, match="noms de colonnes dupliqués"):
        preprocessor._sanitize_columns(dataframe)
