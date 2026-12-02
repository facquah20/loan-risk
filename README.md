# LoanRisk Lab: Loan Default Prediction

A machine-learning project exploring a synthetic loan dataset and predicting
loan default with Random Forest and XGBoost.

## Get started

```bash
cd ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Open the notebooks in `ml/notebooks/` and run the cells from top to bottom:

1. `01-data-exploration.ipynb` explores and visualizes the data.
2. `02-model-training-random-forest.ipynb` trains and evaluates Random Forest.
3. `03-model-training-xgboost.ipynb` trains and evaluates XGBoost.

## Saved models

Fitted pipelines and their metadata are in `ml/models/`. The selected model
artifacts are `random_forest__selected.joblib` and `xgboost__selected.joblib`.
See `ml/models/manifest.json` for the expected input features and model details.

> The dataset is synthetic. These models are for experimentation, not real
> lending decisions.