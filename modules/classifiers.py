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

# ---------------------------------------------------------------------------
# REGISTRY. Order = display order on the Modeling page.
# KNN is implemented and registered. Add one entry per finished algorithm.
#
# Example entry for a stub algorithm (uncomment the import and add the entry):
#
# from modules.algos import naive_bayes
#     {"id": "naive_bayes", "label": "Naive Bayes", "short": "Naive Bayes",
#      "family": "Probabilistic",
#      "description": "Applies Bayes' rule assuming features are independent given the class.",
#      "icon": ":material/percent:", "is_tree": False,
#      "params": naive_bayes.PARAMS, "module": naive_bayes},
#
# Suggested values for the others:
#   c45   "C4.5 Decision Tree"  short "C4.5"  family "Decision tree"  icon ":material/account_tree:"  is_tree True
#   cart  "CART Decision Tree"  short "CART"  family "Decision tree"  icon ":material/park:"          is_tree True
# ---------------------------------------------------------------------------
from modules.algos import knn  # noqa: E402

MODELS: list[dict[str, Any]] = [
    {"id": "knn", "label": "K-Nearest Neighbors", "short": "KNN",
     "family": "Instance-based",
     "description": "Predicts the majority class among the k closest training instances.",
     "icon": ":material/hub:", "is_tree": False, "params": knn.PARAMS, "module": knn},
]

def train_model(model_id: str, df: pd.DataFrame, target: str, params: dict[str, Any],
                test_size: float) -> dict[str, Any]:
    """Split the data, train ONE algorithm and predict its test set.

    Dispatcher: find the MODELS entry whose "id" == model_id, then train it.
    KNN: knn.train(df, target, params, test_size) does the split itself.
    Other algorithms (TODO): split the data the SAME way (test_size from the UI,
    random_state=42, stratified when every class has >= 2 rows) so every
    algorithm sees the same split, then call module.train(), module.predict()
    and, for trees, module.export_tree().

    Parameters
    ----------
    model_id : str      registry id ("knn", "naive_bayes", "c45", "cart")
    df : pd.DataFrame   the (preprocessed) dataset, target column included
    target : str        the class column; every other column is a feature
    params : dict       hyperparameters keyed by ParamSpec "name",
                        e.g. {"k": 5, "metric": "euclidean", "weights": "uniform"}
    test_size : float   share of rows held out for testing, 0.10 - 0.50

    Returns
    -------
    dict with EXACTLY these keys:
        "model_id":     str
        "label":        str          registry "label"
        "model":        dict         {"model_id": str, "fitted": <object returned by
                                     module.train>}. Passed back unchanged to
                                     predict_one(), which dispatches on "model_id".
        "classes":      list[str]    sorted class labels
        "features":     list[str]    feature names in training order
                                     (the Prediction form is built from them)
        "y_test":       list[str]    true labels of the test set
        "y_pred":       list[str]    predictions, same length and order as y_test
        "y_proba":      list[list[float]] | None   test-set probabilities, one
                                     column per class in the order of "classes"
        "n_train":      int
        "n_test":       int
        "params":       dict         the hyperparameters actually used
        "train_time_s": float        seconds, rounded to 2 decimals
        "tree_dot":     str | None   Graphviz DOT of the tree (tree models), else None
        "trained_at":   str          "HH:MM:SS"

    Raises
    ------
    ValueError
        With a user-facing message, e.g. "The target needs at least two classes.",
        "Encode the categorical features before training KNN.",
        "Missing values remain: handle them on the Preprocessing step."
    """
    started = time.perf_counter()
    spec = next((m for m in MODELS if m["id"] == model_id), None)
    if spec is None:
        raise ValueError(f"Unknown algorithm '{model_id}'.")

    if model_id == "knn":
        # KNN does its own split (same rules: test_size, random_state=42).
        out = knn.train(df, target, params, test_size)
        fitted = {"model": out["model"], "features": out["features"], "classes": out["classes"]}
    else:
        # TODO (teammate): split the data (stratified, random_state=42, same as
        # knn.train) and dispatch to modules/algos/<model>.py, then fill `out`
        # with the same keys as knn.train() and `fitted` with the fitted model.
        raise NotImplementedError(
            f"TODO (teammate): dispatch training to modules/algos/{model_id}.py")

    return {
        "model_id": model_id,
        "label": spec["label"],
        "model": {"model_id": model_id, "fitted": fitted},
        "classes": out["classes"],
        "features": out["features"],
        "y_test": out["y_test"],
        "y_pred": out["y_pred"],
        "y_proba": out.get("y_proba"),
        "n_train": out["n_train"],
        "n_test": out["n_test"],
        "params": out["params"],
        "train_time_s": round(time.perf_counter() - started, 2),
        "tree_dot": None,
        "trained_at": datetime.now().strftime("%H:%M:%S"),
    }


def predict_one(model: Any, input_row: dict[str, Any]) -> dict[str, Any]:
    """Classify ONE new instance.

    Dispatcher: read model["model_id"]. KNN: knn.predict(model["fitted"], input_row).
    Other algorithms (TODO): call the module's predict_proba(model["fitted"], X)
    with X = pd.DataFrame([input_row]).

    Parameters
    ----------
    model : dict        the "model" value returned by train_model()
                        ({"model_id": ..., "fitted": ...})
    input_row : dict    {feature_name: value} for EVERY training feature, in
                        any order; numbers for numeric features, str for
                        categorical ones

    Returns
    -------
    dict with EXACTLY these keys:
        "label":         str                predicted class
        "probabilities": dict[str, float]   class -> probability, summing to 1,
                                            sorted from most to least likely
                                            ({label: 1.0} if unavailable)
    """
    model_id = model.get("model_id") if isinstance(model, dict) else None
    if model_id == "knn":
        return knn.predict(model["fitted"], input_row)
    # TODO (teammate): dispatch to the other algorithms' predict_proba()
    raise NotImplementedError(f"TODO (teammate): dispatch the prediction to modules/algos/{model_id}.py")
