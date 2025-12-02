from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# Adjust this if your target column has a slightly different name
TARGET_COL = "Bankrupt?"  # <-- change if needed


def load_data(data_path: Path) -> pd.DataFrame:
    """
    Load the bankruptcy dataset from a CSV file.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found at: {data_path}")

    df = pd.read_csv(data_path)
    return df


def train_val_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 16,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Split the data into train / validation / test sets in a stratified way.
    test_size and val_size are relative to the *full dataset*.
    """
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataframe columns")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # First split into train+val and test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Now split train+val into train and val
    val_relative_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_relative_size,
        stratify=y_train_val,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_baseline_preprocessor() -> Pipeline:
    """
    Build a simple preprocessing pipeline for numeric features:
    - Implied: all features except target are numeric
    - StandardScaler for Logistic Regression
    """
    preprocessor = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )
    return preprocessor
