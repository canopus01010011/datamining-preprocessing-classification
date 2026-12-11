"""
modules/algos/naive_bayes.py - Naive Bayes (two variants: Gaussian and Multinomial).

Owner: Naive Bayes teammate. Only you edit this file.
Called by: the dispatchers in modules/classifiers.py (never by the UI directly).

Never rename these functions or change their signatures without telling
the interface owner.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

# The two variants the interface offers. Both must be supported by train().
VARIANTS: tuple[str, str] = ("Gaussian", "Multinomial")

# ---------------------------------------------------------------------------
# Hyperparameter schema (ParamSpec list, format in modules/preprocessing.py).
# The Modeling page renders these widgets inside the card's "Hyperparameters"
# expander. EMPTY until you implement the algorithm. Example:
#
# PARAMS = [
#     {"name": "variant", "label": "Variant", "widget": "selectbox",
#      "options": list(VARIANTS), "default": "Gaussian",
#      "help": "Gaussian for continuous attributes, Multinomial for counts / encoded categories."},
#     {"name": "alpha", "label": "Smoothing (alpha)", "widget": "slider",
#      "min": 0.0, "max": 2.0, "step": 0.1, "default": 1.0,
#      "help": "Laplace / Lidstone smoothing, used by the Multinomial variant."},
# ]
# ---------------------------------------------------------------------------
PARAMS: list[dict[str, Any]] = []


def train(X_train: pd.DataFrame, y_train: pd.Series, params: dict[str, Any]) -> Any:
    """Fit the model.

    Parameters
    ----------
    X_train : pd.DataFrame   shape (n_train, n_features), feature columns only
    y_train : pd.Series      length n_train, class labels as str
    params : dict            {"variant": "Gaussian" | "Multinomial", "alpha": float}

    Returns
    -------
    Any
        The fitted model object. It is stored by the interface and passed
        back unchanged to predict() / predict_proba().

    Notes
    -----
    Both variants MUST be supported (see VARIANTS). Multinomial needs non-negative numeric features: raise ValueError with a friendly message otherwise (e.g. "Multinomial Naive Bayes needs non-negative values: use min-max normalization 0 to 1.").
    """
    raise NotImplementedError("TODO (teammate): train the Naive Bayes")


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
