# Loan Default Model Training and Evaluation

This document describes the Random Forest and XGBoost training workflows in
[`02-model-training-and-evaluation.ipynb`](../notebooks/02-model-training-and-evaluation.ipynb)
and
[`03-model-training-xgboost.ipynb`](../notebooks/03-model-training-xgboost.ipynb).
Both notebooks use the cleaned loan-default dataset and the shared preprocessing
pipeline in
[`data_processing.py`](../src/housing/data_processing.py).

## Dataset and target

The notebooks call `load_loan_default_data()`, which loads
`data/processed/loan_default_synthetic_cleaned.csv` and returns feature data
`X` and target `y`. The target is `loan_default`, where `1` means default and
`0` means no default. The current cleaned file contains 1,960 rows; the observed
default rate is approximately 42%.

The raw-to-cleaned transformations, feature definitions, and cleaning
assumptions are documented in
[`loan-default-data-processing.md`](./loan-default-data-processing.md). The
training notebooks do not regenerate or modify the cleaned CSV.

## Reproducibility and environment

From the `ml/` directory, install the project and its dependencies in the
virtual environment:

```shell
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The XGBoost notebook requires the `xgboost>=2.0` dependency declared in
[`pyproject.toml`](../pyproject.toml). Open either notebook in Jupyter or VS
Code and run its cells from top to bottom. Both workflows use fixed random
seeds so the reported split and model results can be reproduced with the same
data and compatible library versions.

## Train, validation, and test split

Each notebook loads `(X, y)` first and then makes a stratified random split:

1. Reserve 20% of the rows as a holdout.
2. Divide the holdout equally into validation and test partitions.
3. Use seed `42` for the first split and seed `43` for the second.

For the current dataset, the split contains:

| Partition | Rows | Share | Default rate |
| --- | ---: | ---: | ---: |
| Training | 1,568 | 80% | 42.03% |
| Validation | 196 | 10% | 42.35% |
| Testing | 196 | 10% | 41.84% |

The notebooks check that the row indexes do not overlap and that the three
partitions account for the complete dataset. Stratification preserves similar
target proportions; it does not make the random split representative of future
time periods.

## Preprocessing and leakage prevention

`build_preprocessing_pipeline()` is combined with each estimator in a single
scikit-learn `Pipeline`. The learned transformations are therefore fitted only
when each candidate pipeline is fitted on `(X_train, y_train)`:

- Numeric features: median imputation, followed by standard scaling.
- Categorical features: most-frequent imputation, followed by one-hot
  encoding. Categories not seen during fitting are ignored at transform time.

Validation and test rows are passed through the already-fitted pipeline when
predictions are made. They are not used to calculate imputation statistics,
scaling parameters, or encoded categories. The deterministic cleaning that
produced the processed CSV occurs before this split; it does not estimate
statistics from the full dataset.

## Model selection and evaluation

Each notebook compares three predefined model configurations fitted on the
training partition. Validation ROC-AUC selects the configuration. The selected
pipeline remains fitted on the training partition; it is not refitted on
training plus validation data. The test partition is evaluated after selection
and should not be used for further tuning.

The evaluated metrics are:

- **Accuracy:** fraction of predictions that are correct.
- **Precision:** fraction of predicted defaults that are actual defaults.
- **Recall:** fraction of actual defaults that are detected.
- **F1:** harmonic mean of precision and recall.
- **ROC-AUC:** ranking quality across classification thresholds.
- **Average precision:** precision-recall ranking summary.

Accuracy, precision, recall, and F1 use the estimator's default probability
threshold of 0.5. ROC-AUC and average precision use predicted probabilities.
The notebooks also plot confusion matrices, ROC and precision-recall curves,
validation comparisons, and encoded-feature importances.

### Random Forest

The Random Forest uses 250 trees and `max_features="sqrt"` for all three
candidates. Candidate configurations vary `max_depth` and `min_samples_leaf`.
The validation-selected baseline has `max_depth=None` and
`min_samples_leaf=1`, with validation ROC-AUC **0.742**.

### XGBoost

The XGBoost classifier uses the `hist` tree method, binary logistic objective,
subsampling, and column subsampling. The validation-selected
`shallow_regularized` configuration uses 400 estimators, learning rate `0.04`,
maximum depth `2`, `min_child_weight=3`, and `reg_lambda=2.0`. Its validation
ROC-AUC is **0.748**.

## Recorded test results

The following values are from the saved notebook outputs for the split above.
All rows use the same 196-row test partition.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.694 | 0.677 | 0.512 | 0.583 | 0.783 | 0.695 |
| XGBoost | 0.699 | 0.653 | 0.598 | 0.624 | 0.790 | 0.720 |

On this split, XGBoost has higher recall, F1, ROC-AUC, and average precision;
Random Forest has higher precision. These differences are descriptive, not
proof that one model will perform better on new data. The Random Forest also
scores 1.000 on all reported training metrics, which is a warning sign of
overfitting despite its lower test scores.

## Saved model artifacts

Running both notebooks through their final cells writes eight fitted pipelines
to [`models/`](../models/):

| Model family | Validation candidate artifacts | Selected API artifact |
| --- | --- | --- |
| Random Forest | `random_forest__baseline.joblib`, `random_forest__depth_16_leaf_2.joblib`, `random_forest__depth_10_leaf_4.joblib` | `random_forest__selected.joblib` |
| XGBoost | `xgboost__baseline.joblib`, `xgboost__shallow_regularized.joblib`, `xgboost__deeper.joblib` | `xgboost__selected.joblib` |

The selected files are convenient aliases for the validation-selected
pipelines; each is also present under its candidate name. All files contain the
fitted preprocessing pipeline and classifier, so an API can call
`predict()` or `predict_proba()` without reconstructing the preprocessing
steps. Only the selected candidate is evaluated on the test set. The other
candidate artifacts have validation metrics but no test metrics.

[`manifest.json`](../models/manifest.json) records the selected artifact for
each family, the cleaned input feature names and dtypes, target/classes, split
sizes, candidate parameters, validation metrics, selected-model test metrics,
software versions, and SHA-256 hashes. The manifest's `input_features` list is
the expected DataFrame schema for inference.

Example from the repository root:

```python
import joblib
import pandas as pd

model = joblib.load("ml/models/xgboost__selected.joblib")

def predict_default(request_payload):
    # request_payload must match the cleaned feature schema in manifest.json.
    request_features = pd.DataFrame([request_payload])
    return {
        "prediction": int(model.predict(request_features)[0]),
        "default_probability": float(model.predict_proba(request_features)[0, 1]),
    }
```

For Random Forest, load `ml/models/random_forest__selected.joblib` instead.
Provide the cleaned model-input columns without `loan_default`; the pipeline
expects a DataFrame with the feature columns listed in the manifest. It handles
feature imputation, scaling, and category encoding, but it does not normalize
raw input strings or convert a raw `application_date` into year/month. An API
accepting raw applications therefore needs an input validation and cleaning
layer consistent with
[`data_processing.py`](../src/housing/data_processing.py).

The notebooks overwrite their corresponding artifact files when rerun and
merge their entries into the manifest. The model artifacts were fit on the
training partition only, not refit on validation data. `joblib` files use
Python serialization; load only artifacts from a trusted source and keep the
API environment compatible with the package versions recorded in the manifest.

## Interpretation and limitations

- The dataset is synthetic. Its rates, patterns, feature importances, and
  evaluation scores must not be generalized to real borrowers or used alone
  for lending decisions.
- Results come from one random split and a small validation-based comparison,
  not cross-validation or a broad hyperparameter search. Scores may vary with
  a different dataset version, split, or software version.
- The default 0.5 threshold was not tuned. Any threshold change should be
  chosen using validation data and an explicit precision/recall cost tradeoff;
  the test set should remain untouched until the final evaluation.
- A random split evaluates performance on data resembling the sampled rows.
  If the intended use is to predict future applications, use a chronological
  training/validation/test split based on application year and month.
- Feature importance is model-dependent and is not a causal explanation.