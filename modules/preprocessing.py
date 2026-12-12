from __future__ import annotations
import re
from typing import Any
import numpy as np
import pandas as pd

_MAX_ONE_HOT_CATEGORIES = 100
IQR_FACTOR = 1.5

_STATISTICAL_OPS = frozenset({
    "encoding",
    "minmax",
    "zscore",
    "outliers",
    "discretization",
})


def is_statistical(op_id: str, params: dict[str, Any] | None = None) -> bool:
    if op_id == "missing_values":
        strategy = (params or {}).get("strategy", "Mean")
        return strategy != "Drop rows"
    return op_id in _STATISTICAL_OPS


def check_col(df: pd.DataFrame, columns: list[str] | None, what: str = "column") -> list[str]:
    cols = [str(c) for c in (columns or [])]
    if not cols:
        raise ValueError(f"Select at least one {what}.")
    unknown = [c for c in cols if c not in df.columns]
    if unknown:
        raise ValueError(f"Unknown column(s): {', '.join(unknown)}.")
    return cols


def datetime(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)


def check_num(df: pd.DataFrame, cols: list[str]) -> None:
    bad = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise ValueError(
            f"Not numeric: {', '.join(bad)}. Convert them with Type correction "
            "(below) or encode them first.")


def asfloat(s: pd.Series, name: str) -> pd.Series:
    out = s.astype("float64")
    if np.isinf(out.to_numpy()).any():
        raise ValueError(f"Column '{name}' contains infinite values.")
    if out.isna().all():
        raise ValueError(f"Column '{name}' only contains missing values.")
    return out


def prcnt(part: int, total: int) -> float:
    return round(100.0 * part / total, 1) if total else 0.0


def missing_col(df: pd.DataFrame) -> list[str]:
    return [str(c) for c in df.columns if df[c].isna().any()]


MISSING_STRATEGIES = ["Mean", "Median", "Most frequent", "Drop rows"]


def missing_val(df: pd.DataFrame, strategy: str = "Mean",
                          columns: list[str] | None = None) -> pd.DataFrame:
    if strategy not in MISSING_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'.")

    out = df.copy()
    wanted = [str(c) for c in (columns or [])]

    unknown = [c for c in wanted if c not in out.columns]
    if unknown:
        raise ValueError(f"Unknown column(s): {', '.join(unknown)}.")

    scope = wanted or [str(c) for c in out.columns]
    todo = [c for c in scope if out[c].isna().any()]

    if not todo:
        raise ValueError("No missing values in the selected columns: nothing to do.")

    if strategy == "Drop rows":
        out = out.dropna(subset=todo).reset_index(drop=True)

        if out.empty:
            raise ValueError(
                "Every row has a missing value in these columns: "
                "dropping them would empty the dataset."
            )

        return out

    empty = [c for c in todo if out[c].isna().all()]

    if empty:
        raise ValueError(
            f"Column(s) {', '.join(empty)} contain only missing values: "
            "there is nothing to fill them with. Drop these columns first."
        )

    for c in todo:

        numeric = (
            pd.api.types.is_numeric_dtype(out[c])
            and not pd.api.types.is_bool_dtype(out[c])
        )

        if numeric and strategy in ("Mean", "Median"):

            col = out[c]
            fill_value = (
                col.mean() if strategy == "Mean"
                else col.median()
            )

            is_integer = pd.api.types.is_integer_dtype(col)

            if is_integer and float(fill_value).is_integer():
                out[c] = col.fillna(int(fill_value)).astype(col.dtype)

            elif is_integer:
                out[c] = col.astype("Float64").fillna(float(fill_value))

            else:
                out[c] = col.fillna(fill_value)

        else:
            out[c] = out[c].fillna(
                out[c].mode(dropna=True).iloc[0]
            )

    return out


def drop_col_missing(df: pd.DataFrame, threshold: float = 50.0,
                              columns: list[str] | None = None) -> pd.DataFrame:
    out = df.copy()
    scope = [str(c) for c in (columns or out.columns)]
    share = {c: 100.0 * out[c].isna().mean() for c in scope}
    to_drop = [c for c, p in share.items() if p > float(threshold)]
    if not to_drop:
        raise ValueError(f"No column has more than {threshold:g}% missing values.")
    if len(to_drop) == out.shape[1]:
        raise ValueError("Every column is above the threshold: raise the threshold "
                         "or use another technique.")
    return out.drop(columns=to_drop)


def missing_overview(df: pd.DataFrame) -> pd.DataFrame:
    rows = [{"Column": str(c), "Type": str(df[c].dtype), "Missing": int(df[c].isna().sum()),
             "Missing %": prcnt(int(df[c].isna().sum()), len(df))}
            for c in df.columns if df[c].isna().any()]
    table = pd.DataFrame(rows, columns=["Column", "Type", "Missing", "Missing %"])
    return table.sort_values("Missing", ascending=False).reset_index(drop=True)


def advice_missing(df: pd.DataFrame) -> dict[str, Any]:
    table = missing_overview(df)
    if table.empty:
        return {"title": "Missing values", "message": "No missing values in this dataset."}
    cells = int(df.isna().sum().sum())
    rows_with = int(df.isna().any(axis=1).sum())
    return {"title": "Missing values by column",
            "message": f"{cells} missing cell(s) in {len(table)} column(s); "
                       f"{rows_with} of {len(df)} rows ({prcnt(rows_with, len(df))}%) "
                       "have at least one.",
            "table": table}


def warn_missing(df: pd.DataFrame, strategy: str = "Mean",
                  columns: list[str] | None = None) -> list[str]:
    cols = [c for c in (columns or []) if c in df.columns] or missing_col(df)
    text = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])
            or pd.api.types.is_bool_dtype(df[c])]
    if strategy in ("Mean", "Median") and text:
        return [f"{', '.join(text)}: not numeric, so the most frequent value is used instead "
                f"of the {strategy.lower()}."]
    return []


def remove_dup(df: pd.DataFrame, keep: str = "first") -> pd.DataFrame:
    if keep not in ("first", "last"):
        raise ValueError("Keep must be 'first' or 'last'.")
    n_dup = int(df.duplicated(keep=keep).sum())
    if n_dup == 0:
        raise ValueError("No duplicated rows: nothing to remove.")
    return df.drop_duplicates(keep=keep).reset_index(drop=True)


def advice_dup(df: pd.DataFrame) -> dict[str, Any]:
    extra = int(df.duplicated().sum())
    if extra == 0:
        return {"title": "Duplicated rows", "message": "No duplicated rows in this dataset."}
    involved = df[df.duplicated(keep=False)]
    view = involved.sort_values(list(involved.columns), kind="stable").head(30)
    view = view.rename_axis("Row").reset_index()
    return {"title": "Duplicated rows",
            "message": f"{extra} duplicated row(s) ({prcnt(extra, len(df))}% of the data); "
                       f"{len(involved)} rows are involved. Copies sit next to each other below "
                       f"(first {len(view)} shown).",
            "table": view}


_ID_TOKENS = {"id", "index", "idx", "key", "uuid", "ident", "identifier"}


def drop_col(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    cols = check_col(df, columns)
    if len(set(cols)) >= df.shape[1]:
        raise ValueError("You cannot drop every column.")
    return df.drop(columns=cols).copy()


def looks_id(name: str) -> bool:
    tokens = [t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t]
    return any(t in _ID_TOKENS for t in tokens)


def suggest_col_drop(df: pd.DataFrame, corr_threshold: float = 0.9) -> pd.DataFrame:
    rows: list[dict[str, str]] = []

    def add(col: str, reason: str, details: str, advice: str) -> None:
        rows.append({"Column": col, "Reason": reason, "Details": details, "Advice": advice})

    cols = [str(c) for c in df.columns]
    n = len(df)
    constant: set[str] = set()

    for c in cols:
        s = df[c]
        if s.nunique(dropna=True) <= 1:
            constant.add(c)
            value = s.dropna().iloc[0] if s.notna().any() else None
            detail = "only missing values" if value is None else f"always '{value}'"
            add(c, "Constant column", detail, "Safe to drop")

    buckets: dict[int, list[str]] = {}
    duplicated: set[str] = set()
    for c in cols:
        if c in constant:
            continue
        key = int(pd.util.hash_pandas_object(df[c], index=False).sum())
        for earlier in buckets.setdefault(key, []):
            if df[earlier].equals(df[c]):
                duplicated.add(c)
                add(c, "Duplicated column", f"same values as '{earlier}'", "Safe to drop")
                break
        else:
            buckets[key].append(c)

    nums = [c for c in cols if c not in constant | duplicated
            and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    if len(nums) >= 2:
        data = df[nums].astype("float64")
        corr = data.corr()
        flagged: set[str] = set()
        for j, later in enumerate(nums):
            for earlier in nums[:j]:
                r = corr.loc[earlier, later]
                if pd.isna(r) or abs(r) < corr_threshold or later in flagged:
                    continue
                pair = data[[earlier, later]].dropna()
                a, b = np.polyfit(pair[earlier], pair[later], 1)
                spread = float(pair[later].max() - pair[later].min()) or 1.0
                exact = float(np.abs(pair[later] - (a * pair[earlier] + b)).max()) <= 1e-6 * spread
                flagged.add(later)
                if exact:
                    b = 0.0 if abs(b) <= 1e-6 * spread else b
                    offset = "" if b == 0 else f" {'+' if b > 0 else '-'} {abs(b):.4g}"
                    add(later, "Redundant column",
                        f"'{later}' = {a:.4g} x '{earlier}'{offset}", "Safe to drop")
                else:
                    add(later, "Highly correlated", f"r = {r:.3f} with '{earlier}'", "Check first")

    for c in cols:
        if c in constant or c in duplicated or n == 0:
            continue
        s = df[c].dropna()
        if s.empty:
            continue
        top_value, top_count = s.value_counts().index[0], int(s.value_counts().iloc[0])
        if top_count / len(s) >= 0.99:
            add(c, "Quasi-constant", f"'{top_value}' in {prcnt(top_count, len(s))}% of rows",
                "Check first")
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            mean, std = float(s.mean()), float(s.std(ddof=0))
            if mean != 0 and std / abs(mean) < 1e-3:
                add(c, "Very low variance", f"std / mean = {std / abs(mean):.1e}", "Check first")

    for c in cols:
        s = df[c].dropna()
        if len(s) < 2 or c in constant:
            continue
        ratio = s.nunique() / len(s)
        integer = pd.api.types.is_integer_dtype(s)
        sequential = integer and int(s.max()) - int(s.min()) + 1 == s.nunique()
        text = (not pd.api.types.is_numeric_dtype(s)) and not datetime(s)
        if looks_id(c) and ratio >= 0.9:
            add(c, "Identifier", f"{prcnt(s.nunique(), len(s))}% distinct values and the name looks "
                "like an id", "Check first")
        elif sequential and ratio >= 0.9 and len(s) >= 10:
            add(c, "Identifier", "consecutive integers (looks like a row number)", "Check first")
        elif text and ratio >= 0.95 and len(s) >= 10:
            add(c, "Identifier", f"almost every value is different (e.g. '{s.iloc[0]}')",
                "Check first")

    return pd.DataFrame(rows, columns=["Column", "Reason", "Details", "Advice"])


def advice_drop_col(df: pd.DataFrame) -> dict[str, Any]:
    table = suggest_col_drop(df)
    if table.empty:
        return {"title": "Suggested columns to drop",
                "message": "No constant, duplicated, redundant, highly correlated, low-variance "
                           "or identifier-like column found. You can still pick columns by hand."}
    unique = list(dict.fromkeys(table["Column"]))
    return {"title": "Suggested columns to drop",
            "message": f"{len(unique)} column(s) worth a look. Nothing is dropped until you "
                       "choose and press Apply. Correlations are also visible in "
                       "Exploration > Correlation.",
            "table": table,
            "select": {"columns": unique}, "select_label": "Select all suggested columns"}


_RANGES = {"0 to 1": (0.0, 1.0), "-1 to 1": (-1.0, 1.0)}


def min_max_normalization(df: pd.DataFrame, columns: list[str] | None = None,
                          feature_range: str = "0 to 1") -> pd.DataFrame:
    if feature_range not in _RANGES:
        raise ValueError(f"Unknown range '{feature_range}'.")
    lo, hi = _RANGES[feature_range]
    cols = check_col(df, columns)
    check_num(df, cols)
    out = df.copy()
    for c in cols:
        s = asfloat(out[c], c)
        cmin, cmax = s.min(), s.max()
        if cmax == cmin:
            out[c] = s.where(s.isna(), lo)
        else:
            out[c] = lo + (s - cmin) / (cmax - cmin) * (hi - lo)
    return out


def z_score_standardization(df: pd.DataFrame,
                            columns: list[str] | None = None) -> pd.DataFrame:
    cols = check_col(df, columns)
    check_num(df, cols)
    out = df.copy()
    for c in cols:
        s = asfloat(out[c], c)
        std = s.std(ddof=0)
        out[c] = s.where(s.isna(), 0.0) if std == 0 else (s - s.mean()) / std
    return out


def scaled_state(s: pd.Series) -> str | None:
    s = s.dropna().astype("float64")
    if len(s) < 3 or s.nunique() <= 2:
        return None
    if abs(s.min()) < 1e-9 and abs(s.max() - 1) < 1e-9:
        return "minmax"
    if abs(s.mean()) < 1e-6 and abs(s.std(ddof=0) - 1) < 1e-6:
        return "zscore"
    return None


def scaling_warnings(df: pd.DataFrame, columns: list[str] | None, target: str) -> list[str]:
    cols = [c for c in (columns or []) if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    msgs: list[str] = []
    if not cols:
        return msgs
    states = {c: scaled_state(df[c]) for c in cols}
    already = [c for c, st_ in states.items() if st_ == target]
    other = [c for c, st_ in states.items() if st_ and st_ != target]
    dummies = [c for c in cols if df[c].dropna().nunique() <= 2]
    if already:
        msgs.append(f"{', '.join(already)} already look(s) {'min-max normalized' if target == 'minmax' else 'standardized'}: applying it again changes nothing useful.")
    if other:
        msgs.append(f"{', '.join(other)} already look(s) {'standardized' if target == 'minmax' else 'min-max normalized'}: "
                    "stacking the two scalings is rarely needed, pick one.")
    if dummies:
        msgs.append(f"{', '.join(dummies)} only take two values (0/1 or flags): scaling them is usually pointless.")
    missing = [c for c in cols if df[c].isna().any()]
    if missing:
        msgs.append(f"{', '.join(missing)} still contain missing values: they stay missing "
                    "(fill them first, classifiers need complete data).")
    return msgs


def warn_minmax(df: pd.DataFrame, columns: list[str] | None = None,
                 feature_range: str = "0 to 1") -> list[str]:
    return scaling_warnings(df, columns, "minmax")


def warn_zscore(df: pd.DataFrame, columns: list[str] | None = None) -> list[str]:
    return scaling_warnings(df, columns, "zscore")


DISCRETIZATION_METHODS = ["Equal width", "Equal frequency"]


def discretization(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    bins: int = 4,
    method: str = "Equal width",
) -> pd.DataFrame:
    """Convert numeric columns into ordered interval categories."""
    if method not in DISCRETIZATION_METHODS:
        raise ValueError(f"Unknown discretization method '{method}'.")
    if not isinstance(bins, int) or bins < 2:
        raise ValueError("The number of bins must be an integer of at least 2.")
    cols = check_col(df, columns)
    check_num(df, cols)

    out = df.copy()
    for c in cols:
        s = asfloat(out[c], c)
        if s.dropna().nunique() < bins:
            raise ValueError(
                f"Column '{c}' has fewer distinct values than the requested {bins} bins."
            )
        if method == "Equal width":
            out[c] = pd.cut(s, bins=bins, duplicates="drop").astype("object")
        else:
            try:
                out[c] = pd.qcut(s, q=bins, duplicates="drop").astype("object")
            except ValueError as exc:
                raise ValueError(
                    f"Could not discretize '{c}' into {bins} frequency bins."
                ) from exc
    return out


def clean_cat_val(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    trim_whitespace: bool = True,
    lowercase: bool = True
) -> pd.DataFrame:
    if not trim_whitespace and not lowercase:
        raise ValueError("Select at least one cleaning option.")

    cols = check_col(df, columns)

    out = df.copy()

    for c in cols:
        if not (
            pd.api.types.is_object_dtype(out[c])
            or pd.api.types.is_string_dtype(out[c])
        ):
            raise ValueError(
                f"'{c}' is not a text column. Select categorical text columns only."
            )

        values = out[c].astype("string")

        if trim_whitespace:
            values = values.str.strip()

        if lowercase:
            values = values.str.lower()

        out[c] = values

    return out


ENCODING_METHODS = ["Label encoding", "One-hot encoding"]


def cat_encoding(df: pd.DataFrame, columns: list[str] | None = None,
                         method: str = "Label encoding") -> pd.DataFrame:
    if method not in ENCODING_METHODS:
        raise ValueError(f"Unknown method '{method}'.")
    cols = check_col(df, columns)
    for c in cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f"'{c}' is already numeric: there is nothing to encode.")
        if datetime(df[c]):
            raise ValueError(f"'{c}' is a date: convert or drop it instead of encoding it.")

    out = df.copy()
    if method == "Label encoding":
        for c in cols:
            cats = sorted(out[c].dropna().unique(), key=str)
            codes = out[c].map({v: i for i, v in enumerate(cats)})
            out[c] = codes if codes.isna().any() else codes.astype("int64")
        return out

    pieces: list[pd.DataFrame | pd.Series] = []
    names = set(out.columns) - set(cols)
    for c in out.columns:
        if c not in cols:
            pieces.append(out[c])
            continue
        if out[c].nunique(dropna=True) > _MAX_ONE_HOT_CATEGORIES:
            raise ValueError(f"'{c}' has {out[c].nunique()} distinct values: one-hot would create "
                             "too many columns. Use label encoding, or drop it.")
        dummies = pd.get_dummies(out[c].astype(object).where(out[c].notna()), prefix=c, dtype="int64")
        clash = [n for n in dummies.columns if n in names]
        if clash:
            raise ValueError(f"New column name(s) already used: {', '.join(clash)}. Rename them first.")
        pieces.append(dummies)
    return pd.concat(pieces, axis=1)


def warn_encoding(df: pd.DataFrame, columns: list[str] | None = None,
                   method: str = "Label encoding") -> list[str]:
    cols = [c for c in (columns or []) if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])]
    msgs: list[str] = []
    wide = [c for c in cols if df[c].nunique(dropna=True) > 2]
    if method == "Label encoding" and wide:
        msgs.append(f"Label encoding gives {', '.join(wide)} an artificial order (0 < 1 < 2). "
                    "Distance-based models such as KNN read it as real distances: "
                    "one-hot is safer for nominal categories.")
    if method == "One-hot encoding":
        big = [c for c in cols if df[c].nunique(dropna=True) > 20]
        if big:
            msgs.append(f"{', '.join(big)} has more than 20 categories: one-hot adds that many columns.")
    missing = [c for c in cols if df[c].isna().any()]
    if missing:
        msgs.append(f"{', '.join(missing)} contain missing values "
                    f"({'they stay missing' if method == 'Label encoding' else 'their rows get all zeros'}): "
                    "fill them first.")
    return msgs


OUTLIER_MODES = ["Keep", "Cap (IQR)", "Replace with Mean"]


def outlier_bounds(s: pd.Series) -> dict[str, float]:
    clean = s.dropna().astype("float64")
    if clean.empty or clean.nunique() <= 2:
        return {}
    q1, q3 = float(clean.quantile(0.25)), float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - IQR_FACTOR * iqr
    upper = q3 + IQR_FACTOR * iqr
    inside = clean[(clean >= lower) & (clean <= upper)]
    mean_inside = float(inside.mean()) if not inside.empty else float(clean.mean())
    return {"q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper,
            "mean": mean_inside, "n_outliers": int(((clean < lower) | (clean > upper)).sum())}


def outlier_iqr(df: pd.DataFrame, columns: list[str] | None = None,
                mode: str = "Keep",
                bounds: dict[str, dict[str, float]] | None = None) -> pd.DataFrame:
    if mode not in OUTLIER_MODES:
        raise ValueError(f"Unknown treatment '{mode}'.")
    if mode == "Keep":
        return df.copy()
    cols = check_col(df, columns)
    check_num(df, cols)
    out = df.copy()
    for c in cols:
        s = asfloat(out[c], c)
        b = bounds.get(c) if bounds and c in bounds else outlier_bounds(s)
        if not b:
            continue
        if mode == "Cap (IQR)":
            out[c] = s.clip(lower=b["lower"], upper=b["upper"])
        elif mode == "Replace with Mean":
            mask = (s < b["lower"]) | (s > b["upper"])
            out[c] = s.where(~mask, b["mean"])
    return out


def advice_outlier(df: pd.DataFrame) -> dict[str, Any]:
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]
    rows = []
    for c in nums:
        b = outlier_bounds(df[c])
        if not b:
            continue
        rows.append({"Column": str(c), "Q1": b["q1"], "Q3": b["q3"], "IQR": b["iqr"],
                     "Lower bound": b["lower"], "Upper bound": b["upper"],
                     "Outliers": b["n_outliers"]})
    if not rows:
        return {"title": "IQR outliers",
                "message": "No numeric column with a usable spread was found."}
    return {"title": "IQR outliers per column",
            "message": f"{len(rows)} numeric column(s) analysed with the 1.5 x IQR rule. "
                       "Nothing is changed until you press Apply.",
            "table": pd.DataFrame(rows)}


def warn_outlier(df: pd.DataFrame, columns: list[str] | None = None,
                 mode: str = "Keep") -> list[str]:
    if mode == "Keep":
        return []
    cols = [c for c in (columns or []) if c in df.columns
            and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]
    msgs: list[str] = []
    missing = [c for c in cols if df[c].isna().any()]
    if missing:
        msgs.append(f"{', '.join(missing)} contain missing values: fill them first, the IQR is "
                    "computed on the non-missing values only.")
    binary = [c for c in cols if df[c].dropna().nunique() <= 2]
    if binary:
        msgs.append(f"{', '.join(binary)} only take two values (0/1): outlier treatment is usually "
                    "pointless there.")
    return msgs


PREPROCESSING_OPS: list[dict[str, Any]] = [
    {
        "id": "clean_categorical_values",
        "label": "Clean categorical values",
        "description": "Trim extra spaces and normalize text case in selected categorical columns before encoding.",
        "category": "Cleaning",
        "icon": ":material/text_fields:",
        "params": [
            {
                "name": "columns",
                "label": "Columns",
                "widget": "multiselect",
                "options_from": "categorical_columns",
                "default": [],
            },
            {
                "name": "trim_whitespace",
                "label": "Remove leading/trailing spaces",
                "widget": "checkbox",
                "default": True,
            },
            {
                "name": "lowercase",
                "label": "Convert to lowercase",
                "widget": "checkbox",
                "default": True,
            },
        ],
        "apply": clean_cat_val,
    },
    {
        "id": "remove_duplicates",
        "label": "Remove duplicate rows",
        "description": "Keep one copy of every identical row. Do this first, before any statistic "
                       "is computed.",
        "category": "Cleaning",
        "icon": ":material/content_copy:",
        "params": [
            {"name": "keep", "label": "Occurrence to keep", "widget": "radio",
             "options": ["first", "last"], "default": "first"},
        ],
        "apply": remove_dup,
        "advisor": advice_dup,
    },
    {
        "id": "missing_values",
        "label": "Handle missing values",
        "description": "Fill empty cells with a statistic, or drop the incomplete rows. "
                       "Classifiers cannot train on missing values.",
        "category": "Cleaning",
        "icon": ":material/healing:",
        "params": [
            {"name": "strategy", "label": "Strategy", "widget": "selectbox",
             "options": MISSING_STRATEGIES, "default": "Mean"},
            {"name": "columns", "label": "Columns", "widget": "multiselect",
             "options_from": "columns", "default": [],
             "help": "Leave empty to treat every column that has missing values."},
        ],
        "apply": missing_val,
        "advisor": advice_missing,
        "warn": warn_missing,
    },
    {
        "id": "drop_missing_columns",
        "label": "Drop columns with many missing values",
        "description": "Remove the columns that are too empty to be worth filling. The preview "
                       "shows which ones would go.",
        "category": "Cleaning",
        "icon": ":material/delete_sweep:",
        "params": [
            {"name": "threshold", "label": "Drop columns with more than (% missing)",
             "widget": "slider", "min": 5, "max": 95, "step": 5, "default": 50},
        ],
        "apply": drop_col_missing,
        "advisor": advice_missing,
    },
    {
        "id": "drop_columns",
        "label": "Drop columns",
        "description": "Remove useless columns: review the suggestions, then pick any column by hand. "
                       "The class column you want to predict must be kept.",
        "category": "Feature selection",
        "icon": ":material/view_column:",
        "params": [
            {"name": "columns", "label": "Columns to drop", "widget": "multiselect",
             "options_from": "columns", "default": [],
             "help": "Nothing is dropped until you press Apply."},
        ],
        "apply": drop_col,
        "advisor": advice_drop_col,
    },
    {
        "id": "outliers",
        "label": "Outlier treatment (IQR)",
        "description": "Detect values outside Q1 - 1.5 x IQR and Q3 + 1.5 x IQR and keep, cap, "
                       "or replace them with the mean of the non-outliers.",
        "category": "Cleaning",
        "icon": ":material/compress:",
        "params": [
            {"name": "columns", "label": "Numeric columns", "widget": "multiselect",
             "options_from": "numeric_columns", "default": []},
            {"name": "mode", "label": "Treatment", "widget": "selectbox",
             "options": OUTLIER_MODES, "default": "Keep"},
        ],
        "apply": outlier_iqr,
        "advisor": advice_outlier,
        "warn": warn_outlier,
    },
    {
        "id": "encoding",
        "label": "Categorical encoding",
        "description": "Turn text categories into numbers so that classifiers can use them. "
                       "Do not encode the class column you want to predict.",
        "category": "Transformation",
        "icon": ":material/pin:",
        "params": [
            {"name": "columns", "label": "Columns", "widget": "multiselect",
             "options_from": "categorical_columns", "default": []},
            {"name": "method", "label": "Method", "widget": "radio",
             "options": ENCODING_METHODS, "default": "Label encoding"},
        ],
        "apply": cat_encoding,
        "warn": warn_encoding,
    },
    {
        "id": "minmax",
        "label": "Min-max normalization",
        "description": "Rescale numeric columns to a fixed range so that no column dominates "
                       "distances. Apply it last, after encoding.",
        "category": "Scaling",
        "icon": ":material/straighten:",
        "params": [
            {"name": "columns", "label": "Columns", "widget": "multiselect",
             "options_from": "numeric_columns", "default": "__all__"},
            {"name": "feature_range", "label": "Range", "widget": "radio",
             "options": list(_RANGES), "default": "0 to 1"},
        ],
        "apply": min_max_normalization,
        "warn": warn_minmax,
    },
    {
        "id": "zscore",
        "label": "Z-score standardization",
        "description": "Center numeric columns on 0 with a standard deviation of 1: "
                       "z = (x - mean) / std. Apply it last, after encoding.",
        "category": "Scaling",
        "icon": ":material/stat_0:",
        "params": [
            {"name": "columns", "label": "Columns",
             "widget": "multiselect",
             "options_from": "numeric_columns",
             "default": "__all__"},
        ],
        "apply": z_score_standardization,
        "warn": warn_zscore,
    },
]