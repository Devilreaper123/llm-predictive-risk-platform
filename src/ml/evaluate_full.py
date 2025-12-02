from pathlib import Path

import numpy as np
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
)

from .preprocess import load_data, train_val_test_split
from .models import build_logistic_regression, build_random_forest, build_gbdt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "data.csv"


def evaluate_model(model, X_train, y_train, X_test, y_test, name: str):
    print(f"\n=== {name} ===")
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    print("ROC-AUC:", roc_auc_score(y_test, probs))
    print("Classification report (threshold=0.5):")
    print(classification_report(y_test, preds, digits=4))

    print("Confusion matrix (threshold=0.5):")
    print(confusion_matrix(y_test, preds))

    # Optional: quick threshold sweep
    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6]
    print("\nThreshold sweep:")
    for t in thresholds:
        t_preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, t_preds).ravel()
        print(
            f"  t={t:.2f} -> TP={tp} FP={fp} FN={fn} TN={tn}"
        )


def main():
    df = load_data(DATA_PATH).dropna()
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(df)

    models = {
        "LogisticRegression": build_logistic_regression(),
        "RandomForest": build_random_forest(),
        "GBDT": build_gbdt(),
    }

    for name, model in models.items():
        evaluate_model(model, X_train, y_train, X_test, y_test, name)


if __name__ == "__main__":
    main()
