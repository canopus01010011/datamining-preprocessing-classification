"""
modules/prediction.py - everything the Prediction page needs.

Owner: Evaluation / prediction teammate (Amira Senouci).
Called by: views/prediction.py.

Never rename these functions or change their signatures without telling
the interface owner.

The main pitfall of prediction
------------------------------
The user types RAW values (e.g. outlook = "sunny", age = 41), but the model
was trained on TRANSFORMED values (label-encoded, one-hot, min-max scaled,
imputed...). If the new instance is not transformed with exactly the same
fitted objects (the same min/max, the same mean, the same encoding table),
the model receives numbers on a different scale and its answer is
meaningless.

This is why predict_instance() never re-fits anything: it hands the raw row
to modules.classifiers.predict_one(), which replays the preprocessing
pipeline that was FITTED ON THE TRAINING SPLIT and stored with the model
(modules/pipeline.py, transform_instance), then calls the estimator. The
form itself is built from the ORIGINAL columns (before encoding), so the
user picks categories by name, not by code.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


# ===========================================================================
# Input form
# ===========================================================================
def _nice_step(col: pd.Series) -> float:
    """A readable increment for a float column: about 1/100 of its range,
    rounded down to a power of ten (0.01, 0.1, 1, 10...)."""
    values = col.dropna()
    if values.empty:
        return 0.1
    span = float(values.max() - values.min())
    if span <= 0 or not math.isfinite(span):
        return 0.1
    return float(10 ** math.floor(math.log10(span / 100))) if span >= 1e-9 else 0.1


def _is_numeric(col: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)


def _python(value: Any) -> Any:
    """numpy scalar -> plain Python value (cleaner in widgets and in JSON/CSV)."""
    return value.item() if isinstance(value, np.generic) else value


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
         "default": float | int,   the median
         "min": float | int, "max": float | int,   observed range (for the hint)
         "step": float | int,      1 for integer columns, else ~range/100
         "integer": bool}
    Categorical feature:
        {"name": str, "kind": "categorical",
         "options": list[str],     every observed value, sorted
         "default": str}           the most frequent value
    The interface draws a number input or a selectbox for each field.
    """
    if df is None or df.empty:
        raise ValueError("The dataset is empty, so the input form cannot be built.")
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"These training columns are no longer in the dataset: "
                         f"{', '.join(map(str, missing))}. Train the model again.")

    schema: list[dict[str, Any]] = []
    for name in features:
        col = df[name]
        if _is_numeric(col):
            values = col.dropna()
            # An integer column stays integer even if it was stored as float
            # because of missing values (e.g. 3.0, 5.0, NaN).
            is_int = bool(pd.api.types.is_integer_dtype(col)
                          or (not values.empty and np.all(np.mod(values, 1) == 0)))
            if values.empty:
                lo = hi = default = 0
            else:
                lo, hi, default = values.min(), values.max(), values.median()
            if is_int:
                lo, hi, default = int(lo), int(hi), int(round(float(default)))
            else:
                lo, hi = float(lo), float(hi)
                step = _nice_step(col)
                decimals = max(0, -int(math.floor(math.log10(step)))) if step < 1 else 0
                default = round(float(default), decimals + 1)
            schema.append({"name": str(name), "kind": "numeric", "integer": is_int,
                           "default": default, "min": lo, "max": hi,
                           "step": 1 if is_int else _nice_step(col)})
        else:
            values = col.dropna().astype(str)
            options = sorted(values.unique().tolist()) or ["-"]
            mode = values.mode()
            schema.append({"name": str(name), "kind": "categorical", "options": options,
                           "default": str(mode.iloc[0]) if len(mode) else options[0]})
    return schema


def out_of_range(schema: list[dict[str, Any]], input_row: dict[str, Any]) -> list[str]:
    """Numeric values outside the range seen in the dataset.

    The model can still answer, but it is EXTRAPOLATING: no training example
    looked like this, so the prediction is less reliable (KNN has no close
    neighbour, a tree just puts the value in its outermost branch).
    """
    notes = []
    for field in schema:
        if field["kind"] != "numeric" or field["name"] not in input_row:
            continue
        try:
            value = float(input_row[field["name"]])
        except (TypeError, ValueError):
            continue
        if value < field["min"] or value > field["max"]:
            notes.append(f"{field['name']} = {value:g} is outside the observed range "
                         f"[{field['min']:g}, {field['max']:g}].")
    return notes


# ===========================================================================
# Prediction
# ===========================================================================
def _clean_row(features: list[str], input_row: dict[str, Any]) -> dict[str, Any]:
    """Check that every feature has a value, and drop numpy types."""
    row = {}
    for f in features:
        if f not in input_row:
            raise ValueError(f"A value for '{f}' is missing.")
        value = _python(input_row[f])
        if value is None or (isinstance(value, float) and math.isnan(value)):
            raise ValueError(f"A value for '{f}' is missing.")
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"The value of '{f}' is empty.")
        row[f] = value
    return row


def predict_instance(train_result: dict[str, Any], input_row: dict[str, Any]) -> dict[str, Any]:
    """Predict the class of one new instance, with probabilities.

    Parameters
    ----------
    train_result : dict   the full dict returned by classifiers.train_model()
    input_row : dict      {feature_name: value} for every feature of
                          train_result["features"], as entered in the form

    Returns
    -------
    dict with these keys:
        "label":         str                predicted class
        "probabilities": dict[str, float]   class -> probability, summing to 1,
                                            sorted from most to least likely
        "confidence":    float              probability of "label", in [0, 1]
    and, only when the algorithm provides it:
        "path":          list[str]          rules followed in a decision tree

    Raises ValueError("Friendly message") for invalid input.
    """
    from modules import classifiers   # local import: avoids a circular import

    if not train_result or "model" not in train_result:
        raise ValueError("This model is not trained. Train it on the Modeling step first.")

    # The form shows the ORIGINAL columns (before encoding); fall back to the
    # model features for a model trained without a pipeline.
    columns = list(train_result.get("input_columns") or train_result.get("features") or [])
    row = _clean_row(columns, input_row)

    out = classifiers.predict_one(train_result["model"], row)

    # ---- normalise the probabilities ------------------------------------
    label = str(out["label"])
    probs = {str(c): float(p) for c, p in (out.get("probabilities") or {}).items()}
    if not probs:
        probs = {label: 1.0}
    total = sum(probs.values())
    if total <= 0:
        raise ValueError("The model returned invalid probabilities.")
    probs = {c: p / total for c, p in probs.items()}            # sum exactly to 1
    probs = dict(sorted(probs.items(), key=lambda kv: kv[1], reverse=True))

    result = {"label": label, "probabilities": probs,
              "confidence": float(probs.get(label, max(probs.values())))}
    if out.get("path"):
        result["path"] = list(out["path"])
    return result
