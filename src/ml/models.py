from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_logistic_regression():
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000,
                n_jobs=-1,
                class_weight="balanced"
            )),
        ]
    )


def build_random_forest():
    return Pipeline(
        steps=[
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_split=2,
                n_jobs=-1,
                class_weight="balanced",
                random_state=42
            )),
        ]
    )


def build_gbdt():
    return Pipeline(
        steps=[
            ("clf", XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                scale_pos_weight=10,  # imbalance handling
                random_state=42
            )),
        ]
    )
