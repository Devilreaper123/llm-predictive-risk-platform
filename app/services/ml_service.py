from pathlib import Path
from typing import Dict, List, Tuple
import json

import joblib
import pandas as pd


# Resolve project root: app/services/ml_service.py -> app -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "best_model.pkl"
FEATURE_NAMES_PATH = PROJECT_ROOT / "artifacts" / "metadata" / "feature_names.json"

# Load model once at import time
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

MODEL = joblib.load(MODEL_PATH)

# Load feature names
if not FEATURE_NAMES_PATH.exists():
    raise FileNotFoundError(f"Feature names file not found at {FEATURE_NAMES_PATH}")

with open(FEATURE_NAMES_PATH, "r", encoding="utf-8") as f:
    FEATURE_NAMES: List[str] = json.load(f)

# Simple threshold for binary classification
THRESHOLD = 0.5


def get_feature_names() -> List[str]:
    return FEATURE_NAMES


def build_feature_dataframe(features: Dict[str, float]) -> pd.DataFrame:
    """
    Build a single-row DataFrame, ensuring correct feature order.
    All FEATURE_NAMES must be present in `features`.
    """
    missing = [name for name in FEATURE_NAMES if name not in features]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    row = {name: float(features[name]) for name in FEATURE_NAMES}
    df = pd.DataFrame([row], columns=FEATURE_NAMES)
    return df


def predict_proba_and_label(features: Dict[str, float]) -> Tuple[float, int]:
    """
    Given a dict of feature_name -> value, return (probability, label).
    """
    df = build_feature_dataframe(features)
    proba = float(MODEL.predict_proba(df)[0, 1])
    label = int(proba >= THRESHOLD)
    return proba, label

def predict_from_dataframe_row(df_row) -> Tuple[float, int, dict]:
    """
    Takes a pandas Series row and predicts using the trained model.
    Returns probability, label, and the feature dictionary used.
    """
    # Convert row to dict matching FEATURE_NAMES
    features = {name: float(df_row[name]) for name in FEATURE_NAMES}

    proba, label = predict_proba_and_label(features)
    return proba, label, features
