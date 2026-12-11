
from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import pandas as pd

from modules import pipeline
from modules.algos import c45, knn

MODELS: list[dict[str, Any]] = [
    {"id": "knn", "label": "K-Nearest Neighbors", "short": "KNN",
     "family": "Instance-based",
     "description": "Predicts the majority class among the k closest training instances.",
     "icon": ":material/hub:", "is_tree": False, "params": knn.PARAMS, "module": knn},
    {"id": "c45", "label": "C4.5 Decision Tree (entropy approximation)", "short": "C4.5",
     "family": "Decision tree",
     "description": "Builds an entropy-based decision tree. This approximates C4.5 but uses information gain, not gain ratio.",
     "icon": ":material/account_tree:", "is_tree": True, "params": c45.PARAMS, "module": c45},
]


def train_model(model_id: str, split_input: pd.DataFrame, target: str,
                params: dict[str, Any], test_size: float,
                recipe: list[dict[str, Any]]) -> dict[str, Any]:
    started = time.perf_counter()
    spec = next((m for m in MODELS if m["id"] == model_id), None)
    if spec is None:
        raise ValueError(f"Unknown algorithm '{model_id}'.")

    fitted_pipeline = pipeline.fit_pipeline(split_input, target, recipe, test_size)

    X_train = fitted_pipeline["X_train"]
    X_test = fitted_pipeline["X_test"]
    y_train = fitted_pipeline["y_train"]
    y_test = fitted_pipeline["y_test"]
    classes = fitted_pipeline["classes"]

    if model_id == "knn":
        out = knn.train(X_train, X_test, y_train, y_test, params, classes)
    elif model_id == "c45":
        fitted_model = c45.train(X_train, y_train, params)
        y_pred = c45.predict(fitted_model, X_test)
        probabilities = c45.predict_proba(fitted_model, X_test)
        out = {
            "model": fitted_model,
            "features": [str(column) for column in X_train.columns],
            "classes": [str(value) for value in fitted_model.classes_],
            "y_test": [str(value) for value in y_test],
            "y_pred": y_pred,
            "y_proba": probabilities.values.astype(float).tolist(),
            "params": {
                "max_depth": int(params.get("max_depth", 5)),
                "min_samples_split": int(params.get("min_samples_split", 2)),
                "pruning": bool(params.get("pruning", True)),
                "ccp_alpha": float(fitted_model.ccp_alpha),
                "criterion": "entropy",
            },
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
        }
    else:
        raise NotImplementedError(
            f"TODO (teammate): dispatch training to modules/algos/{model_id}.py")

    tree_dot = None
    if model_id == "c45":
        tree_dot = c45.export_tree(out["model"], out["features"], out["classes"])

    return {
        "model_id": model_id,
        "label": spec["label"],
        "model": {
            "model_id": model_id,
            "fitted": {
                "model": out["model"],
                "features": out["features"],
                "classes": out["classes"],
                "pipeline": fitted_pipeline,
            },
        },
        "classes": out["classes"],
        "features": out["features"],
        "input_columns": fitted_pipeline["input_columns"],
        "y_test": out["y_test"],
        "y_pred": out["y_pred"],
        "y_proba": out.get("y_proba"),
        "n_train": out["n_train"],
        "n_test": out["n_test"],
        "params": out["params"],
        "train_time_s": round(time.perf_counter() - started, 2),
        "tree_dot": tree_dot,
        "trained_at": datetime.now().strftime("%H:%M:%S"),
        "warnings": list(fitted_pipeline.get("warnings") or []),
    }


def max_tree_depth(split_input: pd.DataFrame, target: str,
                   recipe: list[dict[str, Any]], test_size: float,
                   min_samples_split: int = 2) -> int:
    """Measure the unrestricted C4.5-style tree depth on the training split.

    The same preprocessing recipe and deterministic split are used by
    train_model(), so the Streamlit slider offers a data-dependent depth range.
    """
    fitted_pipeline = pipeline.fit_pipeline(split_input, target, recipe, test_size)
    return c45.max_possible_depth(
        fitted_pipeline["X_train"],
        fitted_pipeline["y_train"],
        min_samples_split=min_samples_split,
    )


def predict_one(model: Any, input_row: dict[str, Any]) -> dict[str, Any]:
    model_id = model.get("model_id") if isinstance(model, dict) else None
    fitted = model.get("fitted") if isinstance(model, dict) else None
    if fitted is None:
        raise ValueError("The model is not fitted.")

    fitted_pipeline = fitted.get("pipeline")
    if fitted_pipeline is None:
        raise ValueError("The model has no fitted preprocessing pipeline.")

    transformed = pipeline.transform_instance(fitted_pipeline, input_row)

    if model_id == "knn":
        return knn.predict(fitted, transformed)
    if model_id == "c45":
        features = list(fitted.get("features") or [])
        X_one = pd.DataFrame([transformed], columns=features)
        label = c45.predict(fitted["model"], X_one)[0]
        probability_row = c45.predict_proba(fitted["model"], X_one).iloc[0]
        probabilities = {
            str(class_name): float(probability_row[str(class_name)])
            for class_name in probability_row.index
        }
        probabilities = dict(sorted(probabilities.items(), key=lambda item: item[1], reverse=True))
        return {"label": str(label), "probabilities": probabilities}
    raise NotImplementedError(
        f"TODO (teammate): dispatch the prediction to modules/algos/{model_id}.py")