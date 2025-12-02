from pathlib import Path
import joblib
import json

from .preprocess import (
    load_data,
    train_val_test_split,
)
from .models import (
    build_logistic_regression,
    build_random_forest,
    build_gbdt,
)
from .evaluate import (
    evaluate_and_fit,
    evaluate_trained,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "data.csv"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
METADATA_DIR = PROJECT_ROOT / "artifacts" / "metadata"


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_data(DATA_PATH)
    df = df.dropna()
    print("Data shape after dropping NA:", df.shape)

    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(df)
    print(f"Train size: {X_train.shape[0]}, Val size: {X_val.shape[0]}, Test size: {X_test.shape[0]}")

    candidates = {
        "LogisticRegression": build_logistic_regression(),
        "RandomForest": build_random_forest(),
        "GBDT": build_gbdt(),
    }

    results = []

    for name, model in candidates.items():
        auc, fitted_model = evaluate_and_fit(name, model, X_train, y_train)
        results.append((auc, name, fitted_model))

    # Pick best model
    results.sort(reverse=True, key=lambda x: x[0])
    best_auc, best_name, best_model = results[0]

    print(f"\n🚀 Best model on training split: {best_name} (AUC={best_auc:.4f})")

    # Evaluate best model on the held-out test set
    print("\n=== Test Set Evaluation (Best Model) ===")
    test_auc = evaluate_trained("BestModel(Test)", best_model, X_test, y_test)

    # Save best model
    model_path = MODELS_DIR / "best_model.pkl"
    joblib.dump(best_model, model_path)
    print(f"\nBest model saved to: {model_path}")
    print(f"Final Test ROC-AUC: {test_auc:.4f}")

    # Save feature names (for API inference)
    feature_names = list(X_train.columns)
    feature_path = METADATA_DIR / "feature_names.json"
    with open(feature_path, "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)
    print(f"Saved feature names to: {feature_path}")


if __name__ == "__main__":
    main()
