from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from modules.algos import knn

MODELS: list[dict[str, Any]] = [
    {"id": "knn", "label": "K-Nearest Neighbors", "short": "KNN",
     "family": "Instance-based",
     "description": "Predicts the majority class among the k closest training instances.",
     "icon": ":material/hub:", "is_tree": False, "params": knn.PARAMS, "module": knn},
]

RANDOM_STATE = 42


def split_data(df: pd.DataFrame, target: str, test_size: float):
    if df is None or df.empty:
        raise ValueError("The dataset is empty.")
    if target not in df.columns:
        raise ValueError(f"The target column '{target}' is not in the dataset.")
    if not 0 < float(test_size) < 1:
        raise ValueError("The test set size must be between 0 and 1 (for example 0.2).")
    if df.shape[1] < 2:
        raise ValueError("There is no feature column: the dataset only contains the target.")
    n_missing = int(df[target].isna().sum())
    if n_missing:
        raise ValueError(f"The target '{target}' has {n_missing} missing value(s). "
                         "Remove those rows on the Preprocessing step.")
    if df[target].nunique() < 2:
        raise ValueError(f"The target '{target}' has a single class. A classifier needs at least two.")

    X = df.drop(columns=[target])
    y = df[target]
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                            random_state=RANDOM_STATE)
    except ValueError:
        raise ValueError("The dataset is too small to split into a training and a test set.") from None
    return X_train, X_test, y_train.astype(str), y_test.astype(str)


def _spec(model_id: str | None) -> dict[str, Any]:
    spec = next((m for m in MODELS if m["id"] == model_id), None)
    if spec is None:
        raise NotImplementedError(f"TODO (teammate): register '{model_id}' in MODELS "
                                  f"(modules/classifiers.py) and implement modules/algos/{model_id}.py")
    return spec


def train_model(model_id: str, df: pd.DataFrame, target: str, params: dict[str, Any],
                test_size: float) -> dict[str, Any]:
    started = time.perf_counter()
    spec = _spec(model_id)
    module = spec["module"]
    X_train, X_test, y_train, y_test = split_data(df, target, test_size)
    features = [str(c) for c in X_train.columns]

    fitted = module.train(X_train, y_train, dict(params))
    y_pred = [str(v) for v in module.predict(fitted, X_test)]
    proba = module.predict_proba(fitted, X_test)
    classes = sorted(set(y_train) | set(y_test) | set(y_pred))
    y_proba = proba.reindex(columns=classes, fill_value=0.0).to_numpy(dtype=float).tolist()
    tree_dot = module.export_tree(fitted, features, classes) if spec.get("is_tree") else None

    return {
        "model_id": model_id,
        "label": spec["label"],
        "model": {"model_id": model_id, "fitted": fitted, "features": features},
        "classes": classes,
        "features": features,
        "y_test": [str(v) for v in y_test],
        "y_pred": y_pred,
        "y_proba": y_proba,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "params": dict(params),
        "train_time_s": round(time.perf_counter() - started, 2),
        "tree_dot": tree_dot,
        "trained_at": datetime.now().strftime("%H:%M:%S"),
    }


def predict_one(model: Any, input_row: dict[str, Any]) -> dict[str, Any]:
    spec = _spec(model.get("model_id") if isinstance(model, dict) else None)
    module = spec["module"]
    features = list(model["features"])
    absent = [f for f in features if f not in input_row]
    if absent:
        raise ValueError(f"A value is missing for: {', '.join(absent)}.")
    X = pd.DataFrame([[input_row[f] for f in features]], columns=features)
    label = str(module.predict(model["fitted"], X)[0])
    row = module.predict_proba(model["fitted"], X).iloc[0]
    probabilities = {str(c): float(p) for c, p in row.items()}
    probabilities = dict(sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True))
    return {"label": label, "probabilities": probabilities}