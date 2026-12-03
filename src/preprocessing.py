"""Data loading and preprocessing utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "Algerian_forest_fires_cleaned_dataset.csv"


def load_dataset(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned Algerian forest fires dataset."""
    path = Path(data_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if "Classes" in df.columns:
        df = df.copy()
        df["Classes"] = np.where(
            df["Classes"].astype(str).str.strip().str.lower().str.contains("not fire"),
            0,
            1,
        )
    return df


def prepare_features(
    df: pd.DataFrame,
    target: str = "FWI",
    correlation_threshold: float = 0.85,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Prepare model features, removing highly correlated predictors."""
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' was not found")

    data = df.drop(columns=[column for column in ("day", "month", "year") if column in df.columns])
    X = data.drop(columns=[target])
    y = data[target].copy()

    numeric_columns = X.select_dtypes(include="number").columns
    X = X[numeric_columns].copy()

    corr_matrix = X.corr(numeric_only=True)
    to_drop: set[str] = set()
    for i, column in enumerate(corr_matrix.columns):
        for previous_index in range(i):
            previous = corr_matrix.columns[previous_index]
            if abs(corr_matrix.iloc[i, previous_index]) > correlation_threshold:
                to_drop.add(column)

    X = X.drop(columns=sorted(to_drop))
    return X, y, sorted(to_drop)


def split_and_scale(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.25,
    random_state: int = 42,
):
    """Create a reproducible split and fit scaling on training data only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler
