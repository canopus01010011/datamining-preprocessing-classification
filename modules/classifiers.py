"""
modules/classifiers.py - algorithm registry + the two dispatchers.

Owner: C4.5 + CART teammate (single editor of this file). The KNN owner and
the Naive Bayes teammate only edit their own file in modules/algos/ and ask
this owner to register their algorithm.
Status: KNN is registered and dispatched (implemented by the KNN owner).
The other algorithms are still TODO.
Called by: views/modeling.py (train_model) and modules/prediction.py (predict_one).

One file per algorithm, so teammates never edit the same file:
    modules/algos/knn.py          KNN owner (implemented)
    modules/algos/naive_bayes.py  Naive Bayes teammate (Gaussian + Multinomial)
    modules/algos/c45.py          C4.5 + CART teammate
    modules/algos/cart.py         C4.5 + CART teammate

Never rename these functions or change their signatures without telling
the interface owner.

Registry entry format (one dict per algorithm)
----------------------------------------------
{
    "id":          str   "knn" | "naive_bayes" | "c45" | "cart"
    "label":       str   full name on the card, e.g. "K-Nearest Neighbors"
    "short":       str   compact name for charts and tables, e.g. "KNN"
    "family":      str   pill on the card, e.g. "Instance-based"
    "description": str   one sentence
    "icon":        str   Streamlit Material icon, e.g. ":material/hub:"
    "is_tree":     bool  True -> the interface draws the tree (tree_dot)
    "params":      list[ParamSpec]  the algorithm file's PARAMS
                   (ParamSpec format: see modules/preprocessing.py)
    "module":      the algorithm module (knn, naive_bayes, c45, cart)
}
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import pandas as pd

from modules import pipeline
from modules.algos import knn

MODELS: list[dict[str, Any]] = [
    {"id": "knn", "label": "K-Nearest Neighbors", "short": "KNN",
     "family": "Instance-based",
     "description": "Predicts the majority class among the k closest training instances.",
     "icon": ":material/hub:", "is_tree": False, "params": knn.PARAMS, "module": knn},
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
    else:
        raise NotImplementedError(
            f"TODO (teammate): dispatch training to modules/algos/{model_id}.py")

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
        "tree_dot": None,
        "trained_at": datetime.now().strftime("%H:%M:%S"),
        "warnings": list(fitted_pipeline.get("warnings") or []),
    }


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
    raise NotImplementedError(
        f"TODO (teammate): dispatch the prediction to modules/algos/{model_id}.py")