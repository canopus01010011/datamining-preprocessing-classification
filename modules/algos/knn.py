from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier


METRICS = ["euclidean", "manhattan", "minkowski"]


PARAMS: list[dict[str, Any]] = [
    {"name": "k", "label": "Neighbors (k)", "widget": "slider",
     "min": 1, "max": 25, "step": 1, "default": 5,
     "help": "Number of nearest training rows whose majority class is predicted (TP 2: k = 5)."},
    {"name": "metric", "label": "Distance metric", "widget": "selectbox",
     "options": METRICS, "default": "euclidean",
     "help": "How the distance between two rows is measured."},
]



def _check_features(X: pd.DataFrame) -> pd.DataFrame:
    text_cols = [str(c) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if text_cols:
        raise ValueError(
            f"KNN needs numeric features, but these columns are not numeric: {', '.join(text_cols)}. "
            "Encode them on the Preprocessing step (Categorical encoding), fix their type "
            "with Type correction, or drop them.")
    missing = X.isna().sum()
    missing = missing[missing > 0]
    if len(missing):
        cols = ", ".join(f"{c} ({n})" for c, n in missing.items())
        raise ValueError(f"Missing values in the features: {cols}. "
                         "Handle them on the Preprocessing step before training KNN.")
    return X.astype(float)


def _read_params(params: dict[str, Any]) -> tuple[int, str]:
    k = int(params.get("k", 5))
    metric = str(params.get("metric", "euclidean"))
    if k < 1:
        raise ValueError("k must be at least 1.")
    if metric not in METRICS:
        raise ValueError(f"Unknown distance metric '{metric}'. Choose one of: {', '.join(METRICS)}.")
    return k, metric



# création et entraînement du modèle K-NN
def train(X_train: pd.DataFrame, y_train: pd.Series, params: dict[str, Any]) -> KNeighborsClassifier:

    k, metric = _read_params(params)
    X_train = _check_features(X_train)
    if k > len(X_train):
        raise ValueError(f"k = {k} is larger than the training set ({len(X_train)} rows). "
                         f"Choose k of at most {len(X_train)}, or use a smaller test set.")
    knn_model = KNeighborsClassifier(n_neighbors=k, metric=metric)
    knn_model.fit(X_train, y_train)
    return knn_model



# prédiction
def predict(model: KNeighborsClassifier, X: pd.DataFrame) -> list[str]:
   
    y_pred = model.predict(_check_features(X))
    return [str(v) for v in y_pred]


def predict_proba(model: KNeighborsClassifier, X: pd.DataFrame) -> pd.DataFrame:
    proba = model.predict_proba(_check_features(X))
    return pd.DataFrame(proba, columns=[str(c) for c in model.classes_], index=X.index)


# précision en fonction du nombre de voisins (k)
def accuracy_vs_k(X_train: pd.DataFrame, y_train: pd.Series, k_max: int = 20,
                  metric: str = "euclidean") -> pd.DataFrame:
    _, metric = _read_params({"k": 1, "metric": metric})
    X_train = _check_features(X_train)
    if len(X_train) < 5:
        raise ValueError("5-fold cross-validation needs at least 5 training rows.")
    fold_rows = len(X_train) - int(np.ceil(len(X_train) / 5))   # rows used to fit in each fold
    k_values = np.arange(1, min(int(k_max), fold_rows) + 1)
    accuracies = []
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=int(k), metric=metric)
        scores = cross_val_score(knn, X_train, y_train, cv=5, scoring="accuracy")
        accuracies.append(float(scores.mean()))
    return pd.DataFrame({"k": k_values.astype(int), "accuracy": accuracies})