from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from modules import preprocessing

RANDOM_STATE = 42


def split_data(df: pd.DataFrame, target: str, test_size: float) -> dict[str, Any]:
    if df is None or df.empty:
        raise ValueError("The dataset is empty.")
    if target not in df.columns:
        raise ValueError(f"The target column '{target}' is not in the dataset.")
    if not 0 < float(test_size) < 1:
        raise ValueError("The test set size must be between 0 and 1 (for example 0.2).")

    X = df.drop(columns=[target])
    y = df[target]
    if X.shape[1] == 0:
        raise ValueError("There is no feature column: the dataset only contains the target.")
    if y.isna().any():
        raise ValueError(f"The target '{target}' has missing values. Handle them on the "
                         "Preprocessing step or drop those rows first.")
    if y.nunique() < 2:
        raise ValueError(f"The target '{target}' has a single class. Classification needs at "
                         "least two.")

    y_str = y.astype(str)
    classes = sorted(y_str.unique().tolist())
    n = len(df)
    n_test = int(math.ceil(n * float(test_size)))
    n_test = max(1, min(n - 1, n_test))

    stratify = y_str if y_str.value_counts().min() >= 2 else None
    from sklearn.model_selection import train_test_split
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_str, test_size=n_test, random_state=RANDOM_STATE, stratify=stratify)
    except ValueError:
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_str, test_size=n_test, random_state=RANDOM_STATE)
        except ValueError:
            raise ValueError("The dataset is too small to split into a training and a test set.")

    X_train = X_train.reset_index(drop=True).copy()
    X_test = X_test.reset_index(drop=True).copy()
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "classes": classes,
        "target": target,
        "input_columns": [str(c) for c in X.columns],
        "split": {"n_train": int(len(X_train)), "n_test": int(len(X_test)),
                  "test_size": float(test_size), "random_state": RANDOM_STATE,
                  "stratified": stratify is not None},
    }


def _fit_type_correction(X_train: pd.DataFrame, X_test: pd.DataFrame,
                         params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    from modules import explore
    changes = params.get("changes") or {}
    if not changes:
        return X_train, X_test, {"op_id": "type_correction", "changes": {}, "note": "no changes"}
    train_out = explore.apply_type_changes(X_train, changes)
    test_out = explore.apply_type_changes(X_test, changes)
    return train_out, test_out, {"op_id": "type_correction", "changes": dict(changes)}


def _fit_missing_values(X_train: pd.DataFrame, X_test: pd.DataFrame,
                        y_train: pd.Series,
                        params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[str]]:
    strategy = params.get("strategy", "Mean")
    columns = [str(c) for c in (params.get("columns") or [])]
    scope = columns or [str(c) for c in X_train.columns]

    if strategy == "Drop rows":
        mask_train = X_train[scope].isna().any(axis=1)
        X_train = X_train.loc[~mask_train].reset_index(drop=True)
        y_train = y_train.loc[~mask_train].reset_index(drop=True)
        if X_train.empty:
            raise ValueError("Every training row has a missing value in the selected columns.")
        mask_test = X_test[scope].isna().any(axis=1)
        notes = []
        if mask_test.any():
            notes.append(f"{int(mask_test.sum())} test row(s) had a missing value in the "
                         "selected columns; they were kept and will be filled with the "
                         "training statistics.")
        return X_train, X_test, {"op_id": "missing_values", "strategy": strategy,
                                 "columns": scope, "y_train": y_train}, notes

    fills: dict[str, Any] = {}
    for c in scope:
        if c not in X_train.columns:
            continue
        col = X_train[c]
        is_num = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
        if strategy in ("Mean", "Median") and is_num:
            if col.isna().all():
                raise ValueError(f"Column '{c}' has only missing values in the training set.")
            fills[c] = float(col.mean() if strategy == "Mean" else col.median())
        else:
            mode = col.mode(dropna=True)
            if mode.empty:
                raise ValueError(f"Column '{c}' has only missing values in the training set.")
            fills[c] = mode.iloc[0]

    X_train = X_train.copy()
    X_test = X_test.copy()
    for c, value in fills.items():
        X_train[c] = X_train[c].fillna(value)
        if c in X_test.columns:
            X_test[c] = X_test[c].fillna(value)

    return X_train, X_test, {"op_id": "missing_values", "strategy": strategy,
                             "columns": scope, "fills": fills, "y_train": y_train}, []


def _fit_drop_missing_columns(X_train: pd.DataFrame, X_test: pd.DataFrame,
                              params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    threshold = float(params.get("threshold", 50))
    share = X_train.isna().mean() * 100
    to_drop = [c for c in X_train.columns if share[c] > threshold]
    if not to_drop:
        return X_train, X_test, {"op_id": "drop_missing_columns", "threshold": threshold,
                                 "dropped": []}
    if len(to_drop) >= X_train.shape[1]:
        raise ValueError("Every column is above the missing-value threshold on the training "
                         "set. Raise the threshold or drop specific columns.")
    X_train = X_train.drop(columns=to_drop)
    X_test = X_test.drop(columns=[c for c in to_drop if c in X_test.columns])
    return X_train, X_test, {"op_id": "drop_missing_columns", "threshold": threshold,
                             "dropped": list(to_drop)}


def _fit_drop_columns(X_train: pd.DataFrame, X_test: pd.DataFrame,
                      params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cols = [str(c) for c in (params.get("columns") or [])]
    missing = [c for c in cols if c not in X_train.columns]
    if missing:
        raise ValueError(f"Unknown column(s): {', '.join(missing)}.")
    if not cols:
        return X_train, X_test, {"op_id": "drop_columns", "dropped": []}
    if len(cols) >= X_train.shape[1]:
        raise ValueError("You cannot drop every feature column.")
    X_train = X_train.drop(columns=cols)
    X_test = X_test.drop(columns=[c for c in cols if c in X_test.columns])
    return X_train, X_test, {"op_id": "drop_columns", "dropped": list(cols)}


def _fit_remove_duplicates(X_train: pd.DataFrame, X_test: pd.DataFrame,
                           y_train: pd.Series,
                           params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[str]]:
    keep = params.get("keep", "first")
    if keep not in ("first", "last"):
        keep = "first"
    before = len(X_train)
    combined = X_train.copy()
    combined["__pipeline_target__"] = y_train.values
    combined = combined.drop_duplicates(keep=keep).reset_index(drop=True)
    removed = before - len(combined)
    y_train = combined.pop("__pipeline_target__")
    notes = []
    if removed:
        notes.append(f"{removed} duplicate training row(s) were removed after the split. "
                     "Duplicates that also existed in the test set were left untouched.")
    return combined, X_test, {"op_id": "remove_duplicates", "keep": keep, "removed": removed,
                              "y_train": y_train}, notes


def _fit_clean_categorical(X_train: pd.DataFrame, X_test: pd.DataFrame,
                           params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    columns = [str(c) for c in (params.get("columns") or [])]
    trim = bool(params.get("trim_whitespace", True))
    lower = bool(params.get("lowercase", True))
    if not trim and not lower:
        return X_train, X_test, {"op_id": "clean_categorical_values", "columns": columns}
    if not columns:
        return X_train, X_test, {"op_id": "clean_categorical_values", "columns": []}
    X_train = preprocessing.clean_cat_val(X_train, columns=columns,
                                          trim_whitespace=trim, lowercase=lower)
    X_test = preprocessing.clean_cat_val(X_test, columns=columns,
                                         trim_whitespace=trim, lowercase=lower)
    return X_train, X_test, {"op_id": "clean_categorical_values", "columns": columns,
                             "trim_whitespace": trim, "lowercase": lower}


def _fit_encoding(X_train: pd.DataFrame, X_test: pd.DataFrame,
                  params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    method = params.get("method", "Label encoding")
    columns = [str(c) for c in (params.get("columns") or [])]
    if not columns:
        return X_train, X_test, {"op_id": "encoding", "method": method, "columns": []}

    for c in columns:
        if c not in X_train.columns:
            raise ValueError(f"Unknown column '{c}'.")
        if pd.api.types.is_numeric_dtype(X_train[c]):
            raise ValueError(f"'{c}' is already numeric: nothing to encode.")

    X_train = X_train.copy()
    X_test = X_test.copy()

    if method == "Label encoding":
        mapping: dict[str, dict[Any, int]] = {}
        for c in columns:
            cats = sorted(X_train[c].dropna().unique(), key=str)
            mapping[c] = {v: i for i, v in enumerate(cats)}
            X_train[c] = X_train[c].map(mapping[c])
            X_test[c] = X_test[c].map(mapping[c])
        return X_train, X_test, {"op_id": "encoding", "method": method,
                                 "columns": columns, "mapping": mapping}

    categories: dict[str, list[Any]] = {}
    for c in columns:
        if X_train[c].nunique(dropna=True) > preprocessing._MAX_ONE_HOT_CATEGORIES:
            raise ValueError(f"'{c}' has too many distinct values: one-hot would create "
                             "too many columns.")
        categories[c] = sorted(X_train[c].dropna().unique(), key=str)

    def _encode(df: pd.DataFrame) -> pd.DataFrame:
        pieces: list[pd.Series] = []
        for c in df.columns:
            if c not in columns:
                pieces.append(df[c])
                continue
            for value in categories[c]:
                name = f"{c}_{value}"
                pieces.append(pd.Series(df[c].eq(value).astype("int64"), name=name, index=df.index))
        return pd.concat(pieces, axis=1)

    X_train = _encode(X_train)
    X_test = _encode(X_test)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    return X_train, X_test, {"op_id": "encoding", "method": method,
                             "columns": columns, "categories": categories}


def _fit_minmax(X_train: pd.DataFrame, X_test: pd.DataFrame,
                params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    columns = [str(c) for c in (params.get("columns") or [])]
    columns = [c for c in columns if c in X_train.columns]
    rng = params.get("feature_range", "0 to 1")
    if rng not in preprocessing._RANGES:
        raise ValueError(f"Unknown range '{rng}'.")
    lo, hi = preprocessing._RANGES[rng]
    bounds: dict[str, tuple[float, float]] = {}
    X_train = X_train.copy()
    X_test = X_test.copy()
    for c in columns:
        if not pd.api.types.is_numeric_dtype(X_train[c]):
            raise ValueError(f"'{c}' is not numeric: min-max needs numeric columns.")
        cmin, cmax = float(X_train[c].min()), float(X_train[c].max())
        bounds[c] = (cmin, cmax)
        if cmax == cmin:
            X_train[c] = lo
            if c in X_test.columns:
                X_test[c] = lo
        else:
            X_train[c] = lo + (X_train[c] - cmin) / (cmax - cmin) * (hi - lo)
            if c in X_test.columns:
                X_test[c] = lo + (X_test[c] - cmin) / (cmax - cmin) * (hi - lo)
    return X_train, X_test, {"op_id": "minmax", "columns": columns,
                             "feature_range": rng, "bounds": bounds}


def _fit_zscore(X_train: pd.DataFrame, X_test: pd.DataFrame,
                params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    columns = [str(c) for c in (params.get("columns") or [])]
    columns = [c for c in columns if c in X_train.columns]
    stats: dict[str, tuple[float, float]] = {}
    X_train = X_train.copy()
    X_test = X_test.copy()
    for c in columns:
        if not pd.api.types.is_numeric_dtype(X_train[c]):
            raise ValueError(f"'{c}' is not numeric: z-score needs numeric columns.")
        mean = float(X_train[c].mean())
        std = float(X_train[c].std(ddof=0))
        stats[c] = (mean, std)
        if std == 0:
            X_train[c] = 0.0
            if c in X_test.columns:
                X_test[c] = 0.0
        else:
            X_train[c] = (X_train[c] - mean) / std
            if c in X_test.columns:
                X_test[c] = (X_test[c] - mean) / std
    return X_train, X_test, {"op_id": "zscore", "columns": columns, "stats": stats}


def _fit_outliers(X_train: pd.DataFrame, X_test: pd.DataFrame,
                  params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    mode = params.get("mode", "Keep")
    columns = [str(c) for c in (params.get("columns") or [])]
    columns = [c for c in columns if c in X_train.columns]
    if mode not in preprocessing.OUTLIER_MODES:
        raise ValueError(f"Unknown treatment '{mode}'.")
    bounds: dict[str, dict[str, float]] = {}
    X_train = X_train.copy()
    X_test = X_test.copy()
    for c in columns:
        if not pd.api.types.is_numeric_dtype(X_train[c]):
            raise ValueError(f"'{c}' is not numeric: the IQR needs numeric columns.")
        b = preprocessing.outlier_bounds(X_train[c])
        if not b:
            continue
        bounds[c] = b
    X_train = preprocessing.outlier_iqr(X_train, columns=columns, mode=mode, bounds=bounds)
    X_test = preprocessing.outlier_iqr(X_test, columns=columns, mode=mode, bounds=bounds)
    return X_train, X_test, {"op_id": "outliers", "columns": columns, "mode": mode,
                             "bounds": bounds}


def _fit_discretization(X_train: pd.DataFrame, X_test: pd.DataFrame,
                        params: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    columns = [str(c) for c in (params.get("columns") or [])]
    columns = [c for c in columns if c in X_train.columns]
    bins = int(params.get("bins", 4))
    method = params.get("method", "Equal width")
    if bins < 2:
        raise ValueError("The number of bins must be at least 2.")
    edges: dict[str, list[float]] = {}
    X_train = X_train.copy()
    X_test = X_test.copy()

    for c in columns:
        if not pd.api.types.is_numeric_dtype(X_train[c]):
            raise ValueError(f"'{c}' is not numeric: discretization needs numeric columns.")
        s = X_train[c].dropna().astype("float64")
        if s.nunique() < bins:
            raise ValueError(
                f"Column '{c}' has fewer distinct values than the requested {bins} bins."
            )
        if method == "Equal width":
            cut, fitted_edges = pd.cut(s, bins=bins, duplicates="drop", retbins=True)
        elif method == "Equal frequency":
            cut, fitted_edges = pd.qcut(s, q=bins, duplicates="drop", retbins=True)
        else:
            raise ValueError(f"Unknown discretization method '{method}'.")
        edges[c] = [float(v) for v in fitted_edges]
        X_train[c] = pd.cut(X_train[c], bins=fitted_edges, include_lowest=True).astype("object")
        X_test[c] = pd.cut(X_test[c], bins=fitted_edges, include_lowest=True).astype("object")

    return X_train, X_test, {"op_id": "discretization", "columns": columns,
                             "bins": bins, "method": method, "edges": edges}


def fit_pipeline(split_input: pd.DataFrame, target: str, recipe: list[dict[str, Any]],
                 test_size: float) -> dict[str, Any]:
    if split_input is None or split_input.empty:
        raise ValueError("There is no dataset to split. Import a file first.")
    if target not in split_input.columns:
        raise ValueError(f"The target column '{target}' is not in the dataset.")

    base = split_data(split_input, target, test_size)
    X_train = base["X_train"]
    X_test = base["X_test"]
    y_train = base["y_train"]

    steps: list[dict[str, Any]] = []
    notes: list[str] = []

    for record in recipe:
        op_id = record.get("op_id")
        params = record.get("params") or {}

        if op_id == "missing_values":
            strategy = params.get("strategy", "Mean")
            if strategy == "Drop rows":
                steps.append({"op_id": op_id, "skipped": True,
                              "note": "Drop rows is deterministic and already applied."})
                continue
            X_train, X_test, step, n = _fit_missing_values(X_train, X_test, y_train, params)
            y_train = step.pop("y_train")
            notes.extend(n)
            steps.append(step)
            continue

        if op_id == "drop_columns":
            X_train, X_test, step = _fit_drop_columns(X_train, X_test, params)
            steps.append(step)
            continue

        if op_id == "drop_missing_columns":
            X_train, X_test, step = _fit_drop_missing_columns(X_train, X_test, params)
            steps.append(step)
            continue

        if op_id == "clean_categorical_values":
            X_train, X_test, step = _fit_clean_categorical(X_train, X_test, params)
            steps.append(step)
            continue

        if op_id == "remove_duplicates":
            X_train, X_test, step, n = _fit_remove_duplicates(X_train, X_test, y_train, params)
            y_train = step.pop("y_train")
            notes.extend(n)
            steps.append(step)
            continue

        if op_id == "type_correction":
            X_train, X_test, step = _fit_type_correction(X_train, X_test, params)
            steps.append(step)
            continue

        if op_id == "encoding":
            X_train, X_test, step = _fit_encoding(X_train, X_test, params)
            steps.append(step)
            continue

        if op_id == "minmax":
            X_train, X_test, step = _fit_minmax(X_train, X_test, params)
            steps.append(step)
            continue

        if op_id == "zscore":
            X_train, X_test, step = _fit_zscore(X_train, X_test, params)
            steps.append(step)
            continue

        if op_id == "outliers":
            X_train, X_test, step = _fit_outliers(X_train, X_test, params)
            steps.append(step)
            continue

        if op_id == "discretization":
            X_train, X_test, step = _fit_discretization(X_train, X_test, params)
            steps.append(step)
            continue

        steps.append({"op_id": op_id, "skipped": True})

    X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = base["y_test"].reset_index(drop=True)

    if len(X_train) == 0:
        raise ValueError("The training set is empty after preprocessing.")
    if len(X_test) == 0:
        raise ValueError("The test set is empty after preprocessing.")

    train_bad = X_train.columns[X_train.isna().any()].tolist()
    test_bad = X_test.columns[X_test.isna().any()].tolist()
    if train_bad or test_bad:
        parts = []
        if train_bad:
            parts.append(f"training set: {', '.join(str(c) for c in train_bad)}")
        if test_bad:
            parts.append(f"test set: {', '.join(str(c) for c in test_bad)}")
        raise ValueError(
            "Missing values remain after preprocessing in the "
            + "; ".join(parts)
            + ". Handle them on the Preprocessing step (for example with the "
              "Missing values technique, or Label encoding followed by imputation).")

    features = [str(c) for c in X_train.columns]
    X_test = X_test.reindex(columns=features, fill_value=0)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "classes": base["classes"],
        "features": features,
        "input_columns": base["input_columns"],
        "target": target,
        "split": {**base["split"], "n_train": int(len(X_train)),
                  "n_test": int(len(X_test))},
        "steps": steps,
        "warnings": notes,
    }


def _transform_row_with_numeric(value: Any, column_name: str) -> float:
    if value is None:
        raise ValueError(f"A value for '{column_name}' is missing.")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"The value of '{column_name}' must be a number (got '{value}').")


def transform_instance(pipeline: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    if pipeline is None:
        raise ValueError("No fitted pipeline is available. Train a model first.")

    input_columns = list(pipeline.get("input_columns") or [])
    missing = [c for c in input_columns if c not in row]
    if missing:
        raise ValueError(f"A value for '{missing[0]}' is missing.")

    current = pd.DataFrame([{c: row[c] for c in input_columns}], columns=input_columns)

    for step in pipeline.get("steps") or []:
        op_id = step.get("op_id")

        if op_id == "type_correction":
            from modules import explore
            changes = step.get("changes") or {}
            if changes:
                try:
                    current = explore.apply_type_changes(current, changes)
                except ValueError as exc:
                    raise ValueError(str(exc))
            continue

        if op_id == "drop_columns":
            dropped = step.get("dropped") or []
            current = current.drop(columns=[c for c in dropped if c in current.columns])
            continue

        if op_id == "drop_missing_columns":
            dropped = step.get("dropped") or []
            current = current.drop(columns=[c for c in dropped if c in current.columns])
            continue

        if op_id == "clean_categorical_values":
            columns = [c for c in (step.get("columns") or []) if c in current.columns]
            trim = bool(step.get("trim_whitespace", True))
            lower = bool(step.get("lowercase", True))
            if columns and (trim or lower):
                current = preprocessing.clean_cat_val(current, columns=columns,
                                                      trim_whitespace=trim, lowercase=lower)
            continue

        if op_id == "remove_duplicates":
            continue

        if op_id == "missing_values":
            strategy = step.get("strategy")
            if strategy == "Drop rows" or step.get("skipped"):
                continue
            fills = step.get("fills") or {}
            for c, value in fills.items():
                if c in current.columns and value is not None:
                    current[c] = current[c].fillna(value)
            continue

        if op_id == "encoding":
            method = step.get("method")
            columns = [c for c in (step.get("columns") or []) if c in current.columns]
            if method == "Label encoding":
                mapping = step.get("mapping") or {}
                for c in columns:
                    value = current.at[0, c]
                    table = mapping.get(c, {})
                    if pd.isna(value):
                        raise ValueError(f"A value for '{c}' is missing.")
                    if value not in table:
                        raise ValueError(
                            f"Unknown category '{value}' for column '{c}'. This value was not "
                            "present during training.")
                    current[c] = table[value]
                continue
            categories = step.get("categories") or {}
            pieces: list[pd.Series] = []
            for c in current.columns:
                if c not in columns:
                    pieces.append(current[c])
                    continue
                value = current.at[0, c]
                if pd.isna(value):
                    raise ValueError(f"A value for '{c}' is missing.")
                for cat in categories.get(c, []):
                    name = f"{c}_{cat}"
                    pieces.append(pd.Series([int(value == cat)], name=name, index=current.index))
            current = pd.concat(pieces, axis=1)
            continue

        if op_id == "minmax":
            lo, hi = preprocessing._RANGES.get(step.get("feature_range", "0 to 1"), (0.0, 1.0))
            bounds = step.get("bounds") or {}
            for c, (cmin, cmax) in bounds.items():
                if c not in current.columns:
                    continue
                value = _transform_row_with_numeric(current.at[0, c], c)
                current[c] = lo if cmax == cmin else lo + (value - cmin) / (cmax - cmin) * (hi - lo)
            continue

        if op_id == "zscore":
            stats = step.get("stats") or {}
            for c, (mean, std) in stats.items():
                if c not in current.columns:
                    continue
                value = _transform_row_with_numeric(current.at[0, c], c)
                current[c] = 0.0 if std == 0 else (value - mean) / std
            continue

        if op_id == "outliers":
            mode = step.get("mode", "Keep")
            bounds = step.get("bounds") or {}
            if mode == "Keep":
                continue
            for c, b in bounds.items():
                if c not in current.columns:
                    continue
                value = _transform_row_with_numeric(current.at[0, c], c)
                if mode == "Cap (IQR)":
                    current[c] = min(max(value, b["lower"]), b["upper"])
                elif mode == "Replace with Mean":
                    if value < b["lower"] or value > b["upper"]:
                        current[c] = b["mean"]
                    else:
                        current[c] = value
            continue

        if op_id == "discretization":
            edges = step.get("edges") or {}
            for c, fitted_edges in edges.items():
                if c not in current.columns:
                    continue
                value = _transform_row_with_numeric(current.at[0, c], c)
                interval = pd.cut(
                    pd.Series([value]),
                    bins=fitted_edges,
                    include_lowest=True,
                ).iloc[0]
                current[c] = str(interval)
            continue

    features = list(pipeline.get("features") or [])
    result = {}
    for c in features:
        if c not in current.columns:
            raise ValueError(f"Feature '{c}' is missing after preprocessing.")
        result[c] = current.at[0, c]
    return result