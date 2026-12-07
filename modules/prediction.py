"""
modules/prediction.py - everything the Prediction page needs.

Owner: Evaluation / prediction teammate.
Called by: views/prediction.py.

Never rename these functions or change their signatures without telling
the interface owner.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def input_schema(df: pd.DataFrame, features: list[str]) -> list[dict[str, Any]]:
    """Describe the input form for a new instance (one field per feature).

    Parameters
    ----------
    df : pd.DataFrame      the dataset the model was trained on (working copy)
    features : list[str]   train_model()["features"], in training order

    Returns
    -------
    list[dict], one dict per feature, in the same order as `features`.
    Numeric feature:
        {"name": str, "kind": "numeric",
         "default": float | int,   e.g. the median
         "min": float | int, "max": float | int,   observed range (for the hint)
         "step": float | int,      1 for integer columns, else e.g. 0.1
         "integer": bool}
    Categorical feature:
        {"name": str, "kind": "categorical",
         "options": list[str],     every observed value, sorted
         "default": str}           e.g. the most frequent value
    The interface draws a number input or a selectbox for each field.
    """
    raise NotImplementedError("TODO (teammate): build the input form schema from the dataset columns")


def predict_instance(train_result: dict[str, Any], input_row: dict[str, Any]) -> dict[str, Any]:
    """Predict the class of one new instance, with probabilities.

    Parameters
    ----------
    train_result : dict   the full dict returned by classifiers.train_model()
    input_row : dict      {feature_name: value} for every feature of
                          train_result["features"], as entered in the form

    Returns
    -------
    dict with EXACTLY these keys:
        "label":         str                predicted class
        "probabilities": dict[str, float]   class -> probability, summing to 1,
                                            sorted from most to least likely
        "confidence":    float              probability of "label", in [0, 1]

    Typical implementation: cast the values to the training dtypes, then call
    modules.classifiers.predict_one(train_result["model"], input_row).
    Raise ValueError("Friendly message") for invalid input.
    """
    raise NotImplementedError("TODO (teammate): predict one instance with probabilities")
