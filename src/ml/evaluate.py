from typing import Tuple

from sklearn.metrics import classification_report, roc_auc_score


def evaluate_and_fit(
    name: str,
    model,
    X,
    y,
) -> Tuple[float, object]:
    """
    Fit a model on (X, y) and print evaluation metrics on that same split.
    Returns (auc, fitted_model).
    Used for model selection on the training/validation split.
    """
    print(f"\n=== Training {name} ===")
    model.fit(X, y)

    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    auc = roc_auc_score(y, probs)
    print(f"{name} ROC-AUC: {auc:.4f}")
    print(classification_report(y, preds, digits=4))

    return auc, model


def evaluate_trained(
    name: str,
    model,
    X,
    y,
) -> float:
    """
    Evaluate an already-trained model on a held-out split (e.g. test set).
    Does NOT refit the model.
    Returns AUC.
    """
    print(f"\n=== {name} Evaluation ===")

    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    auc = roc_auc_score(y, probs)
    print(classification_report(y, preds, digits=4))
    print(f"{name} ROC-AUC: {auc:.4f}")

    return auc
