# Algerian Forest Fires — FWI Prediction

A modular machine-learning project for predicting the **Fire Weather Index (FWI)** from Algerian forest-fire weather observations. The repository compares cross-validated ridge, lasso, and elastic-net regression models and includes low/rainy, moderate, and high-risk scenario predictions.

## Dataset

The project uses the Algerian Forest Fires dataset for two regions: Bejaia and Sidi-Bel-Abbès. The original update file was cleaned and converted into `data/Algerian_forest_fires_cleaned_dataset.csv`.

Key variables include temperature, relative humidity, wind speed, rain, fuel moisture codes (FFMC, DMC, DC), fire behavior indices (ISI, BUI), region, fire class, and the target:

- **FWI**: Fire Weather Index (continuous regression target)
- **Classes**: fire or not fire, converted to a binary feature during preprocessing
- **Region**: 0 for Bejaia; 1 for Sidi-Bel-Abbès

## Methodology

1. Load and clean the CSV data.
2. Remove date columns that are not direct weather predictors.
3. Encode the fire class as binary values.
4. Remove highly correlated features (default threshold: $|r| > 0.85$).
5. Split into training and test sets with a fixed random seed.
6. Fit `StandardScaler` on training data only.
7. Train and evaluate `RidgeCV`, `LassoCV`, and `ElasticNetCV` with 5-fold cross-validation.
8. Compare MAE, RMSE, and $R^2$.
9. Build scenario inputs using the exact `X_train.columns` order.

## Project Structure

```text
wildfire-fwi-regularized-regression/
├── data/
│   ├── Algerian_forest_fires_cleaned_dataset.csv
│   └── Algerian_forest_fires_dataset_UPDATE.csv
├── notebooks/
│   ├── model_training.ipynb
│   └── Ridg_Lasso_LR_Project.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train_models.py
│   └── inference.py
├── models/
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup

From the project root:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Usage

Launch the notebooks:

```bash
jupyter notebook
```

Open the files under `notebooks/`. They are designed to run from the project root or VS Code workspace root.

### Reusable Python example

```python
from src.preprocessing import load_dataset, prepare_features, split_and_scale
from src.train_models import train_regularized_models, results_table
from src.inference import predict_scenarios

df = load_dataset()
X, y, dropped = prepare_features(df)
X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = split_and_scale(X, y)

results = train_regularized_models(X_train_scaled, y_train, X_test_scaled, y_test)
print(results_table(results))

predictions = predict_scenarios(results["RidgeCV"].model, scaler, X_train.columns.tolist())
print(predictions)
```

All scenario values are inserted by feature name and reindexed to `X_train.columns`, preventing column-order mismatch and `KeyError` problems.

## Original Work

The original notebooks are retained under `notebooks/` with their outputs and exploratory/modeling logic. The `src/` package provides the reusable modular implementation.

## Git

After reviewing changes:

```bash
git add .
git commit -m "Reorganize project and add modular FWI prediction pipeline"
git push
```
