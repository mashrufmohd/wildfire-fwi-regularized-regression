"""Cross-validated regularized regression training and evaluation."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class ModelResult:
    name: str
    model: object
    predictions: np.ndarray
    mae: float
    rmse: float
    r2: float


def train_regularized_models(
    X_train_scaled,
    y_train,
    X_test_scaled,
    y_test,
    cv: int = 5,
) -> dict[str, ModelResult]:
    """Fit RidgeCV, LassoCV, and ElasticNetCV and evaluate on test data."""
    candidates = {
        "RidgeCV": RidgeCV(alphas=np.logspace(-3, 3, 100), cv=cv),
        "LassoCV": LassoCV(alphas=np.logspace(-4, 1, 100), cv=cv, max_iter=10000, random_state=42),
        "ElasticNetCV": ElasticNetCV(alphas=np.logspace(-4, 1, 100), cv=cv, max_iter=10000, random_state=42),
    }

    results: dict[str, ModelResult] = {}
    for name, model in candidates.items():
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
        results[name] = ModelResult(
            name=name,
            model=model,
            predictions=predictions,
            mae=mean_absolute_error(y_test, predictions),
            rmse=mean_squared_error(y_test, predictions) ** 0.5,
            r2=r2_score(y_test, predictions),
        )
    return results


def results_table(results: dict[str, ModelResult]) -> list[dict]:
    return [
        {
            "model": result.name,
            "MAE": result.mae,
            "RMSE": result.rmse,
            "R2": result.r2,
        }
        for result in results.values()
    ]
