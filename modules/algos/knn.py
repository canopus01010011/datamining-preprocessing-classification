from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

METRICS = ["euclidean", "manhattan", "minkowski"]
WEIGHTS = ["uniform", "distance"]

PARAMS: list[dict[str, Any]] = [
    {"name": "k", "label": "Neighbors (k)", "widget": "slider",
     "min": 1, "max": 25, "step": 1, "default": 5,
     "help": "Number of nearest training rows that vote for the class."},
    {"name": "metric", "label": "Distance metric", "widget": "selectbox",
     "options": METRICS, "default": "euclidean",
     "help": "How the distance between two rows is measured. Minkowski uses p = 2."},
    {"name": "weights", "label": "Vote weighting", "widget": "radio",
     "options": WEIGHTS, "default": "uniform",
     "help": "uniform: every neighbor counts the same. distance: closer neighbors count more."},
]


def _check_params(params: dict[str, Any]) -> tuple[int, str, str]:
    k = int(params.get("k", 5))
    metric = str(params.get("metric", "euclidean"))
    weights = str(params.get("weights", "uniform"))
    if k < 1:
        raise ValueError("k must be at least 1.")
    if metric not in METRICS:
        raise ValueError(f"Unknown distance metric '{metric}'. Choose one of: {', '.join(METRICS)}.")
    if weights not in WEIGHTS:
        raise ValueError(f"Unknown vote weighting '{weights}'. Choose uniform or distance.")
    return k, metric, weights


def _check_matrix(X_train: pd.DataFrame, X_test: pd.DataFrame) -> None:
    if X_train is None or X_test is None or X_train.empty or X_test.empty:
        raise ValueError("The training or test set is empty.")
    bad = [str(c) for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
    if bad:
        raise ValueError(
            f"KNN needs numeric features, but these columns are not numeric: {', '.join(bad)}. "
            "Encode them on the Preprocessing step.")
    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Missing values remain in the features. Handle them on the "
                         "Preprocessing step.")
    extra = [c for c in X_test.columns if c not in X_train.columns]
    if extra:
        raise ValueError(f"Test set has columns the training set does not: {', '.join(extra)}.")


def train(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series,
          y_test: pd.Series, params: dict[str, Any], classes: list[str]) -> dict[str, Any]:
    k, metric, weights = _check_params(params)
    _check_matrix(X_train, X_test)

    y_train = y_train.astype(str).reset_index(drop=True)
    y_test = y_test.astype(str).reset_index(drop=True)

    if k > len(X_train):
        raise ValueError(f"k = {k} is larger than the training set ({len(X_train)} rows). "
                         f"Choose k of at most {len(X_train)}, or use a smaller test set.")

    X_train = X_train.reset_index(drop=True).astype("float64")
    X_test = X_test.reindex(columns=X_train.columns).reset_index(drop=True).astype("float64")

    model = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    return {
        "model": model,
        "features": [str(c) for c in X_train.columns],
        "classes": [str(c) for c in model.classes_],
        "y_test": [str(v) for v in y_test],
        "y_pred": [str(v) for v in y_pred],
        "y_proba": [[float(p) for p in row] for row in y_proba],
        "params": {"k": k, "metric": metric, "weights": weights},
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }


def predict(trained: dict[str, Any], input_row: dict[str, Any]) -> dict[str, Any]:
    model = trained["model"]
    features = list(trained["features"])
    values = []
    for f in features:
        if f not in input_row:
            raise ValueError(f"A value for '{f}' is missing.")
        try:
            values.append(float(input_row[f]))
        except (TypeError, ValueError):
            raise ValueError(f"The value of '{f}' must be a number (got '{input_row[f]}').") from None
    X = pd.DataFrame([values], columns=features)
    proba = model.predict_proba(X)[0]
    probabilities = {str(c): float(p) for c, p in zip(model.classes_, proba)}
    probabilities = dict(sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True))
    return {"label": str(model.predict(X)[0]), "probabilities": probabilities}


def predict_proba(trained: dict[str, Any], X: pd.DataFrame) -> pd.DataFrame:
    model = trained["model"]
    features = list(trained["features"])
    aligned = X.reindex(columns=features).astype("float64")
    proba = model.predict_proba(aligned)
    return pd.DataFrame(proba, columns=[str(c) for c in model.classes_], index=X.index)


def accuracy_vs_k(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series,
                  y_test: pd.Series, k_max: int,
                  metric: str = "euclidean", weights: str = "uniform") -> pd.DataFrame:
    if metric not in METRICS:
        raise ValueError(f"Unknown distance metric '{metric}'. Choose one of: {', '.join(METRICS)}.")
    if weights not in WEIGHTS:
        raise ValueError(f"Unknown vote weighting '{weights}'. Choose uniform or distance.")
    _check_matrix(X_train, X_test)

    X_train = X_train.reset_index(drop=True).astype("float64")
    y_train = y_train.astype(str).reset_index(drop=True)

    if len(X_train) < 5:
        raise ValueError("5-fold cross-validation needs at least 5 training rows.")

    fold_rows = len(X_train) - int(np.ceil(len(X_train) / 5))
    k_upper = min(int(k_max), fold_rows)
    if k_upper < 1:
        raise ValueError("k_max must be at least 1.")

    rows = []
    for k in range(1, k_upper + 1):
        estimator = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
        scores = cross_val_score(estimator, X_train, y_train, cv=5, scoring="accuracy")
        rows.append({"k": k, "accuracy": float(scores.mean())})
    return pd.DataFrame(rows, columns=["k", "accuracy"])