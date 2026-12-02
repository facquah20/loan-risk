# Loan Default Data Processing

This document describes the cleaning assumptions and model-preparation steps in
[`data_processing.py`](../src/housing/data_processing.py) for the raw
[`loan_default_synthetic_raw.csv`](../data/raw/loan_default_synthetic_raw.csv)
dataset and its cleaned output,
[`loan_default_synthetic_cleaned.csv`](../data/processed/loan_default_synthetic_cleaned.csv).

## Data flow

`clean_and_save_loan_default_data()` reads the raw CSV, validates and cleans
records, and saves the result under `data/processed/`. The cleaned file contains
the normalized feature columns and binary `loan_default` target. It omits
`loan_id` and `application_date`; the date is represented by
`application_year` and `application_month`.

`load_loan_default_data()` reads that cleaned CSV and returns `(X, y)`. It
defaults to the processed path or accepts a different processed-file path. The
preprocessing pipeline returns model-ready feature values; it does not train a
classifier.

## Cleaning assumptions

These are explicit rules in the implementation, not claims that every record
has been independently verified:

- **Duplicate records:** exact duplicate rows are discarded. Rows with the
  same `loan_id` but different values are treated as conflicting records and
  raise an error rather than being resolved arbitrarily.
- **Identifiers:** `loan_id` is not used as a model feature, since it is an
  identifier rather than borrower or loan information.
- **Dates:** dates are parsed using mixed-format parsing with `dayfirst=True`.
  This interprets ambiguous slash-separated dates as day/month/year. Invalid
  dates become missing values. The model receives year and month, not the raw
  date.
- **Text categories:** values are trimmed and lowercased. Known variants are
  unified: `m`/`f` to `male`/`female`; `bachelors`/`masters` to
  `bachelor`/`master`; `highschool` to `high school`; `self employed` to
  `self-employed`; `western region` to `western`; `y`/`n` to `yes`/`no`; and
  `mobile` to `mobile app`. Other category values are retained after
  normalization.
- **Numeric strings:** characters other than digits, decimal points, and
  minus signs are stripped before conversion. This handles values such as
  currency strings and comma-separated amounts. Values that still cannot be
  parsed become missing.
- **Implausible numeric values:** values outside the following assumed ranges
  are treated as missing:
  - Age: 18–100 years.
  - Years employed: 0–70 years, and no more than `age - 14`.
  - Dependents, previous loans, and late payments: non-negative.
  - Monthly income, existing debt, and savings: non-negative.
  - Loan amount and loan term: greater than zero.
  - Interest rate: 0–100 percent.
  - Credit score: 300–850.

These rules intentionally do not cap large positive income, debt, savings, or
loan amounts unless they exceed one of the stated ranges. In particular,
unusually large positive amounts remain in the data and are scaled along with
the other numeric features.

## Model preprocessing

`build_preprocessing_pipeline()` operates on the cleaned features and fits its
learned transformations on whichever data is passed to `fit`:

1. Missing numeric values are filled with the training data's median.
2. Numeric features are standardized using the training data's mean and
   standard deviation.
3. Missing categorical values are filled with the training data's most common
   value.
4. Categorical features are one-hot encoded. Categories not seen during
   fitting are ignored during transformation rather than causing an error.

The target is not imputed or transformed by this pipeline. It must be present,
non-missing, and contain only `0` and `1`; otherwise cleaning or data
preparation raises an error. Additional CSV columns are ignored, and all
required raw or cleaned feature columns must be present at their respective
stage.

## Recommended use

Create and activate a virtual environment from the `ml/` directory, then
install the project in editable mode. This makes the `housing` package
importable while keeping edits in `src/` immediately available:

```shell
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Then split the labeled data before fitting the preprocessor. This ensures that
imputation and scaling statistics are learned from training data only:

```python
from sklearn.model_selection import train_test_split

from housing.data_processing import (
    build_preprocessing_pipeline,
    clean_and_save_loan_default_data,
    load_loan_default_data,
)

clean_and_save_loan_default_data()
X, y = load_loan_default_data()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = build_preprocessing_pipeline()
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
```

Use the same fitted preprocessor to transform validation, test, and future
records; do not fit it again on those records.

The example uses a random stratified split as a baseline. If the intended use
is predicting defaults on future applications, sort and split chronologically
using `application_year` and `application_month` so training data precedes
evaluation data.
