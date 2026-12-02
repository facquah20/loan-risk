"""Data loading and preprocessing for the loan-default dataset."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "loan_default"
DATA_DIRECTORY = Path(__file__).resolve().parents[2] / "data"
DEFAULT_RAW_DATA_PATH = DATA_DIRECTORY / "raw" / "loan_default_synthetic_raw.csv"
DEFAULT_PROCESSED_DATA_PATH = (
    DATA_DIRECTORY / "processed" / "loan_default_synthetic_cleaned.csv"
)

RAW_FEATURE_COLUMNS = (
    "loan_id",
    "application_date",
    "age",
    "gender",
    "marital_status",
    "dependents",
    "education",
    "employment_status",
    "years_employed",
    "region",
    "monthly_income_ghs",
    "loan_purpose",
    "loan_amount_ghs",
    "loan_term_months",
    "interest_rate_pct",
    "credit_score",
    "previous_loans",
    "late_payments_12m",
    "existing_debt_ghs",
    "has_collateral",
    "owns_home",
    "savings_balance_ghs",
    "application_channel",
)

CLEAN_FEATURE_COLUMNS = (
    *RAW_FEATURE_COLUMNS[2:],
    "application_year",
    "application_month",
)

NUMERIC_FEATURES = (
    "age",
    "dependents",
    "years_employed",
    "monthly_income_ghs",
    "loan_amount_ghs",
    "loan_term_months",
    "interest_rate_pct",
    "credit_score",
    "previous_loans",
    "late_payments_12m",
    "existing_debt_ghs",
    "savings_balance_ghs",
    "application_year",
    "application_month",
)

CATEGORICAL_FEATURES = (
    "gender",
    "marital_status",
    "education",
    "employment_status",
    "region",
    "loan_purpose",
    "has_collateral",
    "owns_home",
    "application_channel",
)


def _clean_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw values and extract usable features without fitting on data."""
    missing_columns = set(RAW_FEATURE_COLUMNS).difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {sorted(missing_columns)}")

    cleaned = dataframe.loc[:, list(RAW_FEATURE_COLUMNS)].copy()

    for column in CATEGORICAL_FEATURES:
        values = cleaned[column].astype("string").str.strip().str.casefold()
        values = values.mask(values.eq(""), pd.NA)
        cleaned[column] = values.astype(object).where(values.notna(), float("nan"))

    aliases = {
        "gender": {"m": "male", "f": "female"},
        "education": {
            "bachelors": "bachelor",
            "masters": "master",
            "highschool": "high school",
        },
        "employment_status": {"self employed": "self-employed"},
        "region": {"western region": "western"},
        "has_collateral": {"y": "yes", "n": "no"},
        "application_channel": {"mobile": "mobile app"},
    }
    for column, mapping in aliases.items():
        cleaned[column] = cleaned[column].replace(mapping)

    numeric_columns = set(NUMERIC_FEATURES).difference(
        {"application_year", "application_month"}
    )
    for column in numeric_columns:
        values = cleaned[column].astype("string").str.replace(
            r"[^0-9.\-]", "", regex=True
        )
        cleaned[column] = pd.to_numeric(values, errors="coerce")

    application_dates = pd.to_datetime(
        cleaned["application_date"].astype("string"),
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )
    cleaned["application_year"] = application_dates.dt.year.astype(float)
    cleaned["application_month"] = application_dates.dt.month.astype(float)

    cleaned.loc[~cleaned["age"].between(18, 100), "age"] = float("nan")
    cleaned.loc[cleaned["dependents"] < 0, "dependents"] = float("nan")
    cleaned.loc[
        (cleaned["years_employed"] < 0) | (cleaned["years_employed"] > 70),
        "years_employed",
    ] = float("nan")
    impossible_employment = cleaned["years_employed"] > cleaned["age"] - 14
    cleaned.loc[impossible_employment, "years_employed"] = float("nan")

    for column in ("monthly_income_ghs", "existing_debt_ghs", "savings_balance_ghs"):
        cleaned.loc[cleaned[column] < 0, column] = float("nan")
    cleaned.loc[cleaned["loan_amount_ghs"] <= 0, "loan_amount_ghs"] = float("nan")
    cleaned.loc[
        ~cleaned["interest_rate_pct"].between(0, 100), "interest_rate_pct"
    ] = float("nan")
    cleaned.loc[
        ~cleaned["credit_score"].between(300, 850), "credit_score"
    ] = float("nan")
    cleaned.loc[cleaned["loan_term_months"] <= 0, "loan_term_months"] = float("nan")
    cleaned.loc[cleaned["previous_loans"] < 0, "previous_loans"] = float("nan")
    cleaned.loc[cleaned["late_payments_12m"] < 0, "late_payments_12m"] = float("nan")

    return cleaned.drop(columns=["loan_id", "application_date"])


def _validate_target(dataframe: pd.DataFrame) -> pd.Series:
    target = dataframe[TARGET_COLUMN]
    if target.isna().any():
        raise ValueError(f"{TARGET_COLUMN} contains missing values")
    numeric_target = pd.to_numeric(target, errors="raise")
    if not numeric_target.isin((0, 1)).all():
        raise ValueError(f"{TARGET_COLUMN} must contain only 0 and 1")
    return numeric_target.astype("int64").rename(TARGET_COLUMN)


def clean_loan_default_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean raw records and retain the validated target alongside the features."""
    required_columns = {*RAW_FEATURE_COLUMNS, TARGET_COLUMN}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    data = dataframe.loc[:, [*RAW_FEATURE_COLUMNS, TARGET_COLUMN]].copy()
    data = data.drop_duplicates()

    conflicting_ids = (
        data.groupby("loan_id", dropna=False)
        .nunique(dropna=False)
        .gt(1)
        .any(axis=1)
    )
    if conflicting_ids.any():
        ids = conflicting_ids[conflicting_ids].index.tolist()
        raise ValueError(f"Conflicting rows found for loan IDs: {ids[:5]}")

    target = _validate_target(data)
    features = _clean_features(data)
    return pd.concat([features, target], axis=1)


def clean_and_save_loan_default_data(
    raw_path: str | Path = DEFAULT_RAW_DATA_PATH,
    processed_path: str | Path = DEFAULT_PROCESSED_DATA_PATH,
) -> Path:
    """Clean the raw CSV and save the result under the processed data directory."""
    cleaned = clean_loan_default_data(pd.read_csv(raw_path))
    output_path = Path(processed_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    return output_path


def prepare_features_and_target(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split cleaned data into features and target.

    Split the returned features and target before fitting
    :func:`build_preprocessing_pipeline` to avoid validation/test leakage.
    """
    required_columns = {*CLEAN_FEATURE_COLUMNS, TARGET_COLUMN}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    data = dataframe.loc[:, [*CLEAN_FEATURE_COLUMNS, TARGET_COLUMN]].copy()
    target = _validate_target(data)
    return data.drop(columns=TARGET_COLUMN), target


def load_loan_default_data(
    path: str | Path = DEFAULT_PROCESSED_DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the cleaned CSV and return features and labels."""
    return prepare_features_and_target(pd.read_csv(path))


def build_preprocessing_pipeline() -> Pipeline:
    """Build train-fitted imputers, an encoder, and a numeric scaler."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            ),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
        ]
    )
