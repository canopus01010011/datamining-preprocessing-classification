"""
modules/classifiers.py - algorithm registry + the two dispatchers.

Owner: C4.5 + CART teammate (single editor of this file). The KNN owner and
the Naive Bayes teammate only edit their own file in modules/algos/ and ask
this owner to register their algorithm.
Status: KNN, Naive Bayes, C4.5, and CART are registered and dispatched.
Called by: views/modeling.py (train_model) and modules/prediction.py (predict_one).

One file per algorithm, so teammates never edit the same file:
    modules/algos/knn.py          KNN owner (implemented)
    modules/algos/naive_bayes.py  Naive Bayes teammate (GaussianNB + CategoricalNB)
    modules/algos/c45.py          C4.5 + CART teammate
    modules/algos/cart.py         CART (taken by the evaluation / prediction teammate)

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
from modules.algos import c45, cart, knn, naive_bayes

MODELS: list[dict[str, Any]] = [
    {"id": "knn", "label": "K-Nearest Neighbors", "short": "KNN",
     "family": "Instance-based",
     "description": "Predicts the majority class among the k closest training instances.",
     "icon": ":material/hub:", "is_tree": False, "params": knn.PARAMS, "module": knn},
    {"id": "naive_bayes", "label": "Naive Bayes", "short": "NB",
     "family": "Probabilistic",
     "description": "Applies Bayes' theorem assuming independent features (GaussianNB or CategoricalNB).",
     "icon": ":material/casino:", "is_tree": False,
     "params": naive_bayes.PARAMS, "module": naive_bayes},
    {"id": "c45", "label": "C4.5 Decision Tree", "short": "C4.5",
     "family": "Decision tree",
     "description": "Entropy-based decision tree (a scikit-learn approximation of C4.5).",
     "icon": ":material/account_tree:", "is_tree": True, "params": c45.PARAMS, "module": c45},
    {"id": "cart", "label": "CART Decision Tree", "short": "CART",
     "family": "Decision tree",
     "description": "Binary tree built top-down, each split chosen to minimise the Gini impurity.",
     "icon": ":material/account_tree:", "is_tree": True, "params": cart.PARAMS, "module": cart},
]


def _train_tree_like(module: Any, X_train: pd.DataFrame, X_test: pd.DataFrame,
                     y_train: pd.Series, y_test: pd.Series,
                     params: dict[str, Any]) -> dict[str, Any]:
    """Adapter for algorithm files that follow the standard contract
    train(X, y, params) -> model / predict(model, X) / predict_proba(model, X).

    Returns the same dict shape as knn.train(), so train_model() handles every
    algorithm the same way afterwards.
    """
    y_train = y_train.astype(str).reset_index(drop=True)
    y_test = y_test.astype(str).reset_index(drop=True)
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reindex(columns=X_train.columns).reset_index(drop=True)

    model = module.train(X_train, y_train, params)
    y_pred = module.predict(model, X_test)
    proba = module.predict_proba(model, X_test)
    classes = [str(c) for c in proba.columns]
    return {
        "model": model,
        "features": [str(c) for c in X_train.columns],
        "classes": classes,
        "y_test": [str(v) for v in y_test],
        "y_pred": [str(v) for v in y_pred],
        "y_proba": [[float(p) for p in row] for row in proba.to_numpy()],
        "params": dict(getattr(model, "params", None) or params),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }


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

    tree_dot = None
    if model_id == "knn":
        out = knn.train(X_train, X_test, y_train, y_test, params, classes)
    elif model_id == "naive_bayes":
        out = _train_tree_like(naive_bayes, X_train, X_test, y_train, y_test, params)
    elif model_id == "c45":
        out = _train_tree_like(c45, X_train, X_test, y_train, y_test, params)
        tree_dot = c45.export_tree(out["model"], out["features"], out["classes"])
    elif model_id == "cart":
        out = _train_tree_like(cart, X_train, X_test, y_train, y_test, params)
        tree_dot = cart.export_tree(out["model"], out["features"], out["classes"])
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
        "tree_dot": tree_dot,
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
    if model_id == "naive_bayes":
        X = pd.DataFrame([transformed], columns=fitted["features"])
        proba = naive_bayes.predict_proba(fitted["model"], X).iloc[0]
        probabilities = {str(c): float(p) for c, p in proba.items()}
        probabilities = dict(sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True))
        return {"label": naive_bayes.predict(fitted["model"], X)[0], "probabilities": probabilities}
    if model_id == "c45":
        X = pd.DataFrame([transformed], columns=fitted["features"])
        proba = c45.predict_proba(fitted["model"], X).iloc[0]
        probabilities = {str(c): float(p) for c, p in proba.items()}
        probabilities = dict(sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True))
        return {"label": c45.predict(fitted["model"], X)[0], "probabilities": probabilities}
    if model_id == "cart":
        X = pd.DataFrame([transformed], columns=fitted["features"])
        proba = cart.predict_proba(fitted["model"], X).iloc[0]
        probabilities = {str(c): float(p) for c, p in proba.items()}
        probabilities = dict(sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True))
        return {"label": cart.predict(fitted["model"], X)[0], "probabilities": probabilities,
                "path": cart.decision_path(fitted["model"], transformed)}
    raise NotImplementedError(
        f"TODO (teammate): dispatch the prediction to modules/algos/{model_id}.py")