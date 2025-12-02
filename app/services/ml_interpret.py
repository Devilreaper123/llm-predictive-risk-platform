import numpy as np
from typing import List, Dict
from .ml_service import MODEL, FEATURE_NAMES


def get_top_ml_drivers(n: int = 5) -> List[Dict]:
    """
    Extract top feature importances or coefficients from the model.
    Works for LogisticRegression or tree-based models.
    """
    clf = MODEL.named_steps.get("clf")

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        return []

    idx = np.argsort(importances)[::-1][:n]

    return [
        {"feature": FEATURE_NAMES[i], "importance": float(importances[i])}
        for i in idx
    ]
