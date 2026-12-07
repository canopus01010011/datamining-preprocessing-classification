"""
modules/algos/c45.py - C4.5 Decision Tree.

Owner: C4.5 + CART teammate. Only you edit this file.
Called by: the dispatchers in modules/classifiers.py (never by the UI directly).

Never rename these functions or change their signatures without telling
the interface owner.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Hyperparameter schema (ParamSpec list, format in modules/preprocessing.py).
# The Modeling page renders these widgets inside the card's "Hyperparameters"
# expander. EMPTY until you implement the algorithm. Example:
#
# PARAMS = [
#     {"name": "max_depth", "label": "Max depth", "widget": "slider",
#      "min": 1, "max": 20, "step": 1, "default": 5},
#     {"name": "min_samples_split", "label": "Min samples to split", "widget": "slider",
#      "min": 2, "max": 20, "step": 1, "default": 2},
#     {"name": "pruning", "label": "Post-pruning", "widget": "checkbox", "default": True},
# ]
# ---------------------------------------------------------------------------
PARAMS: list[dict[str, Any]] = []


def train(X_train: pd.DataFrame, y_train: pd.Series, params: dict[str, Any]) -> Any:
    """Fit the model.

    Parameters
    ----------
    X_train : pd.DataFrame   shape (n_train, n_features), feature columns only
    y_train : pd.Series      length n_train, class labels as str
    params : dict            {"max_depth": int, "min_samples_split": int, "pruning": bool}

    Returns
    -------
    Any
        The fitted model object. It is stored by the interface and passed
        back unchanged to predict() / predict_proba() / export_tree().

    Notes
    -----
    C4.5 splits on gain ratio. scikit-learn has no true C4.5; document which approach you use (own implementation, a library, or DecisionTreeClassifier(criterion="entropy") as an approximation).
    """
    raise NotImplementedError("TODO (teammate): train the C4.5 Decision Tree")


def predict(model: Any, X: pd.DataFrame) -> list[str]:
    """Predict the class of every row of X.

    Parameters
    ----------
    X : pd.DataFrame   same feature columns, same order as X_train

    Returns
    -------
    list[str], length len(X), one class label per row.
    """
    raise NotImplementedError("TODO (teammate): predict classes")


def predict_proba(model: Any, X: pd.DataFrame) -> pd.DataFrame:
    """Class probabilities for every row of X.

    Returns
    -------
    pd.DataFrame, shape (len(X), n_classes), columns = class labels (str),
    each row summing to 1.
    """
    raise NotImplementedError("TODO (teammate): predict class probabilities")


def export_tree(model: Any, feature_names: list[str], class_names: list[str]) -> str:
    """Describe the fitted tree for the interface's tree drawing.

    Returns
    -------
    str
        A Graphviz DOT string ("digraph { ... }"), e.g. from
        sklearn.tree.export_graphviz(model, out_file=None, feature_names=...,
        class_names=..., rounded=True). Leaves should show the predicted
        class. Rendered in the browser by st.graphviz_chart (no system
        Graphviz install needed).
    """
    raise NotImplementedError("TODO (teammate): export the C4.5 Decision Tree as Graphviz DOT")
