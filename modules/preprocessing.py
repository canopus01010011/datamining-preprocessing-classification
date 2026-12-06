"""
modules/preprocessing.py - preprocessing techniques + their registry.

Owner: Preprocessing teammate.
Called by: views/preprocessing.py (the whole page is GENERATED from
`PREPROCESSING_OPS`).

How it works
------------
1. Implement a technique function below (replace its NotImplementedError).
2. Register it by adding an entry to `PREPROCESSING_OPS` (copy the commented
   example at the bottom of this file).
The interface then shows a card for it, with its parameter widgets, a live
before/after preview, the Apply button and the history. No UI change needed.
While the registry is empty, the page shows a "Waiting for
modules/preprocessing.py" card.

Note: column TYPE correction is already provided by modules/explore.py
(type_correction_panel / apply_type_changes) and shown on the same page.
Do not duplicate it here.

Never rename these functions or change their signatures without telling
the interface owner.

Registry entry format
---------------------
{
    "id":          str   unique, snake_case, never changes (stored in the history)
    "label":       str   short name shown in the list, e.g. "Remove duplicates"
    "description": str   one sentence shown on the parameters card
    "category":    str   filter pill: "Cleaning", "Scaling", "Transformation",
                         "Feature selection" (a new value creates a new pill)
    "icon":        str   a Streamlit Material icon, e.g. ":material/healing:"
    "params":      list[ParamSpec]   widgets rendered automatically (see below)
    "apply":       the function: apply(df, **params) -> NEW pd.DataFrame
}

ParamSpec format (also used by modules/algos/*.py)
------------------------------------------------
{
    "name":    str   keyword argument passed to the function
    "label":   str   widget label
    "widget":  "selectbox" | "radio" | "slider" | "number" | "multiselect" | "checkbox"
    "options": list  fixed choices (selectbox / radio / multiselect)
    "options_from": "columns" | "numeric_columns" | "categorical_columns"
                     dynamic choices from the current dataset (instead of "options")
    "default": Any   initial value; on a multiselect "__all__" selects every option
    "min", "max", "step": numbers (slider / number)
    "help":    str   optional tooltip
}

Rules for every technique function
----------------------------------
* Receives the CURRENT dataset `df` (never modify it in place: work on
  df.copy()) plus the widget values as keyword arguments.
* Returns a NEW pd.DataFrame. Rows / columns may be added or removed.
  Keep a default RangeIndex (call .reset_index(drop=True) after dropping rows).
* For invalid input, raise ValueError("Friendly message"), e.g.
  "Select at least one column." The interface shows it in the preview card.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def handle_missing_values(df: pd.DataFrame, strategy: str = "Mean",
                          columns: list[str] | None = None) -> pd.DataFrame:
    """Fill or drop missing values.

    Parameters
    ----------
    strategy : "Mean" | "Median" | "Most frequent" | "Drop rows"
        Mean / Median apply to numeric columns; categorical columns always
        use the most frequent value.
    columns : list[str] | None
        Columns to treat. Empty or None = every column that has a NaN.

    Returns
    -------
    pd.DataFrame, same columns. Same number of rows, or fewer with "Drop rows".
    """
    raise NotImplementedError("TODO (teammate): fill or drop missing values")


def remove_duplicates(df: pd.DataFrame, keep: str = "first") -> pd.DataFrame:
    """Drop fully duplicated rows.

    Parameters
    ----------
    keep : "first" | "last"   which occurrence to keep

    Returns
    -------
    pd.DataFrame, same columns, fewer or equal rows, index reset.
    """
    raise NotImplementedError("TODO (teammate): remove duplicate rows")


def min_max_normalization(df: pd.DataFrame, columns: list[str] | None = None,
                          feature_range: str = "0 to 1") -> pd.DataFrame:
    """Rescale numeric columns to a fixed range.

    Parameters
    ----------
    columns : list[str]          numeric columns to rescale (at least one)
    feature_range : "0 to 1" | "-1 to 1"

    Returns
    -------
    pd.DataFrame, same shape; the selected columns are floats in the range.
    """
    raise NotImplementedError("TODO (teammate): min-max normalization")


def z_score_standardization(df: pd.DataFrame,
                            columns: list[str] | None = None) -> pd.DataFrame:
    """Center numeric columns on 0 with a standard deviation of 1.

    Parameters
    ----------
    columns : list[str]   numeric columns to standardize (at least one)

    Returns
    -------
    pd.DataFrame, same shape; the selected columns are floats.
    """
    raise NotImplementedError("TODO (teammate): z-score standardization")


def discretization(df: pd.DataFrame, columns: list[str] | None = None,
                   bins: int = 4, strategy: str = "Equal width") -> pd.DataFrame:
    """Turn numeric columns into interval labels.

    Parameters
    ----------
    columns : list[str]   numeric columns to discretize (at least one)
    bins : int            number of intervals, 2-10
    strategy : "Equal width" | "Equal frequency"

    Returns
    -------
    pd.DataFrame, same shape; the selected columns become `object` (str)
    labels such as "bin 1" ... "bin k" (or interval strings).
    """
    raise NotImplementedError("TODO (teammate): discretization")


def categorical_encoding(df: pd.DataFrame, columns: list[str] | None = None,
                         method: str = "Label encoding") -> pd.DataFrame:
    """Encode categorical columns as numbers.

    Parameters
    ----------
    columns : list[str]   categorical columns to encode (at least one)
    method : "Label encoding" | "One-hot encoding"

    Returns
    -------
    pd.DataFrame.
    * Label encoding: same shape, the selected columns become integers.
    * One-hot: each selected column is replaced by one 0/1 int column per
      category, named "<column>_<category>".
    """
    raise NotImplementedError("TODO (teammate): categorical encoding")


def drop_columns(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Remove the selected columns.

    Parameters
    ----------
    columns : list[str]   columns to remove (at least one, never all of them)

    Returns
    -------
    pd.DataFrame, same rows, fewer columns.
    """
    raise NotImplementedError("TODO (teammate): drop columns")


# ---------------------------------------------------------------------------
# REGISTRY - EMPTY until techniques are implemented. Order = display order.
# The interface reads this list; register a technique only once it works.
#
# Example entry (copy, uncomment, adapt):
#
# {
#     "id": "missing_values",
#     "label": "Handle missing values",
#     "description": "Fill empty cells with a statistic, or drop the incomplete rows.",
#     "category": "Cleaning",
#     "icon": ":material/healing:",
#     "params": [
#         {"name": "strategy", "label": "Strategy", "widget": "selectbox",
#          "options": ["Mean", "Median", "Most frequent", "Drop rows"], "default": "Mean"},
#         {"name": "columns", "label": "Columns", "widget": "multiselect",
#          "options_from": "columns", "default": [],
#          "help": "Leave empty to treat every column that has missing values."},
#     ],
#     "apply": handle_missing_values,
# },
#
# Suggested entries for the other techniques (same format):
#   remove_duplicates  "Cleaning"          params: keep (radio: first / last)
#   minmax             "Scaling"           params: columns (numeric_columns, "__all__"),
#                                                  feature_range (radio: "0 to 1" / "-1 to 1")
#   zscore             "Scaling"           params: columns (numeric_columns, "__all__")
#   discretization     "Transformation"    params: columns (numeric_columns), bins (slider 2-10),
#                                                  strategy (selectbox: Equal width / Equal frequency)
#   encoding           "Transformation"    params: columns (categorical_columns),
#                                                  method (radio: Label encoding / One-hot encoding)
#   drop_columns       "Feature selection" params: columns (columns)
# ---------------------------------------------------------------------------
PREPROCESSING_OPS: list[dict[str, Any]] = []
