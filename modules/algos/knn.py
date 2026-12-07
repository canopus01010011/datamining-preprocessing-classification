"""
modules/algos/knn.py - K-Nearest Neighbors (scikit-learn, as in TP2).

Owner: KNN owner (also the interface owner). Only the KNN owner edits this file.
Called by: modules/classifiers.py (train_model / predict_one dispatchers) and,
for the "Choose k" chart, by views/modeling.py through ui/safe.py.

Pipeline (same steps as TP2):
    1. features = every column except the target, all numeric, no NaN
    2. train_test_split(test_size=..., random_state=42), stratified when
       every class has at least 2 rows
    3. KNeighborsClassifier(n_neighbors=k, metric=..., weights=...).fit()
    4. predict() and predict_proba() on the test set
No metric is computed here (that is modules/evaluation.py), except the
accuracy curve of accuracy_vs_k(), which is the TP2 "choose k" step.

Every user-facing problem raises ValueError("plain message"): the interface
shows it in a styled error card. This module never imports ui/ or views/.

Never rename these functions or change their signatures without telling
the interface owner.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

RANDOM_STATE = 42  # same split for every algorithm, so comparisons are fair
METRICS = ["euclidean", "manhattan", "minkowski"]
WEIGHTS = ["uniform", "distance"]

# ---------------------------------------------------------------------------
# Hyperparameter schema (ParamSpec list, format in modules/preprocessing.py).
# The Modeling page renders these widgets in the KNN card.
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _check_params(params: dict[str, Any]) -> tuple[int, str, str]:
    """Read k / metric / weights from the widget values, with defaults."""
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


def _features_and_target(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Step 1: separate X / y and validate them for a distance-based model."""
    if df is None or df.empty:
        raise ValueError("The dataset is empty.")
    if target not in df.columns:
        raise ValueError(f"The target column '{target}' is not in the dataset.")
    X = df.drop(columns=[target])
    y = df[target]
    if X.shape[1] == 0:
        raise ValueError("There is no feature column: the dataset only contains the target.")

    # KNN computes distances, so every feature must be a number.
    # (bool columns, e.g. from one-hot encoding, count as 0 / 1)
    text_cols = [str(c) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if text_cols:
        raise ValueError(
            f"KNN needs numeric features, but these columns are not numeric: {', '.join(text_cols)}. "
            "Encode them on the Preprocessing step (Categorical encoding), fix their type "
            "with Type correction, or drop them.")

    # Missing values: a distance cannot be computed with NaN.
    missing = X.isna().sum()
    missing = missing[missing > 0]
    if len(missing):
        cols = ", ".join(f"{c} ({n})" for c, n in missing.items())
        raise ValueError(f"Missing values in the features: {cols}. "
                         "Handle them on the Preprocessing step before training KNN.")
    n_missing_y = int(y.isna().sum())
    if n_missing_y:
        raise ValueError(f"The target '{target}' has {n_missing_y} missing value(s). "
                         "Remove those rows on the Preprocessing step.")

    y = y.astype(str)
    if y.nunique() < 2:
        raise ValueError(f"The target '{target}' has a single class. KNN needs at least two classes.")
    return X.astype(float), y


def _split(X: pd.DataFrame, y: pd.Series, test_size: float):
    """Step 2: train / test split, stratified when every class has >= 2 rows."""
    if not 0 < float(test_size) < 1:
        raise ValueError("The test set size must be between 0 and 1 (for example 0.2).")
    stratify = y if y.value_counts().min() >= 2 else None
    try:
        return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify)
    except ValueError:
        # The test set can be too small to hold one row of each class:
        # fall back to a normal split instead of failing.
        try:
            return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)
        except ValueError:
            raise ValueError("The dataset is too small to split into a training and a test set.") from None


def _check_k(k: int, n_train: int) -> None:
    if k > n_train:
        raise ValueError(f"k = {k} is larger than the training set ({n_train} rows). "
                         f"Choose k of at most {n_train}, or use a smaller test set.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def train(df: pd.DataFrame, target: str, params: dict[str, Any], test_size: float) -> dict[str, Any]:
    """Split the data, fit KNN and predict the test set.

    Parameters
    ----------
    df : pd.DataFrame   the (preprocessed) dataset, target column included
    target : str        the class column; every other column is a feature
    params : dict       {"k": int, "metric": "euclidean" | "manhattan" | "minkowski",
                         "weights": "uniform" | "distance"}
    test_size : float   share of rows held out for testing, e.g. 0.2

    Returns
    -------
    dict:
        "model":    KNeighborsClassifier   the fitted estimator
        "features": list[str]              feature names, training order
        "classes":  list[str]              sorted class labels (= model.classes_)
        "y_test":   list[str]              true labels of the test set
        "y_pred":   list[str]              predictions, same order as y_test
        "y_proba":  list[list[float]]      one row per test row, one column per
                                           class in the order of "classes"
        "params":   dict                   {"k", "metric", "weights"} actually used
        "n_train":  int
        "n_test":   int

    Raises
    ------
    ValueError   text features, missing values, < 2 classes, k > training rows.
    """
    k, metric, weights = _check_params(params)
    X, y = _features_and_target(df, target)                       # 1. features / target
    X_train, X_test, y_train, y_test = _split(X, y, test_size)    # 2. split
    _check_k(k, len(X_train))

    model = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
    model.fit(X_train, y_train)                                   # 3. fit

    y_pred = model.predict(X_test)                                # 4. predict
    y_proba = model.predict_proba(X_test)
    return {
        "model": model,
        "features": [str(c) for c in X.columns],
        "classes": [str(c) for c in model.classes_],
        "y_test": [str(v) for v in y_test],
        "y_pred": [str(v) for v in y_pred],
        "y_proba": [[float(p) for p in row] for row in y_proba],
        "params": {"k": k, "metric": metric, "weights": weights},
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }


def predict(trained: dict[str, Any], input_row: dict[str, Any]) -> dict[str, Any]:
    """Classify ONE new instance.

    Parameters
    ----------
    trained : dict     a dict with at least "model" and "features", as returned by train()
    input_row : dict   {feature_name: value} for every feature; values are cast to float

    Returns
    -------
    {"label": str, "probabilities": {class: float}}, probabilities summing to 1,
    sorted from most to least likely.
    """
    model = trained["model"]
    features = list(trained["features"])
    values = []
    for f in features:                                  # same order as training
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


def accuracy_vs_k(df: pd.DataFrame, target: str, test_size: float, k_max: int,
                  metric: str = "euclidean", weights: str = "uniform") -> pd.DataFrame:
    """TP2 step "choose k": test accuracy for k = 1 .. k_max on the SAME split as train().

    Returns
    -------
    pd.DataFrame with columns "k" (int) and "accuracy" (float in [0, 1]),
    one row per k. k_max is capped at the number of training rows.
    """
    _check_params({"k": 1, "metric": metric, "weights": weights})
    X, y = _features_and_target(df, target)
    X_train, X_test, y_train, y_test = _split(X, y, test_size)
    k_max = min(int(k_max), len(X_train))
    if k_max < 1:
        raise ValueError("k_max must be at least 1.")
    rows = []
    for k in range(1, k_max + 1):
        model = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
        model.fit(X_train, y_train)
        rows.append({"k": k, "accuracy": float(accuracy_score(y_test, model.predict(X_test)))})
    return pd.DataFrame(rows, columns=["k", "accuracy"])
