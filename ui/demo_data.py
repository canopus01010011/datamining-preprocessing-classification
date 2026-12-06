"""
ui/demo_data.py - DESIGN PREVIEW DATA. Owned by the interface owner.

Set DEMO_MODE = True to preview every page fully populated (for screenshots
and the report). The pages that depend on modules still being written
(Preprocessing techniques, Modeling, Evaluation, Prediction) then read the
fake versions below instead of modules/. Every name mirrors a stub function
or registry with the same signature and return format. Nothing here is real.

Import and Exploration ALWAYS use the teammates' real code
(modules/data_loader.py, modules/explore.py), in both modes. So does every
algorithm registered in modules/classifiers.py (today KNN): ui/safe.py puts
the real entry in place of its demo twin below. In DEMO_MODE
the Import page also offers "Use demo dataset" (demo_dataset() below) when
data/ contains no sample file.

DEMO_MODE = False (default): the views call modules/ for real, and show
"Waiting for modules/..." cards for whatever is not implemented yet.

modules/ never imports this file. Logic teammates should not edit it.
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

# The single switch. Keep False in the version you hand to teammates.
DEMO_MODE: bool = False


# ===========================================================================
# Fake dataset (Iris-like, with defects so preprocessing has visible effects)
# ===========================================================================
_PROFILE = {
    "setosa": [(5.0, 0.35), (3.4, 0.38), (1.5, 0.17), (0.25, 0.10)],
    "versicolor": [(5.9, 0.52), (2.8, 0.31), (4.3, 0.47), (1.33, 0.20)],
    "virginica": [(6.6, 0.64), (3.0, 0.32), (5.6, 0.55), (2.03, 0.27)],
}
_FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def _iris_like(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for species, profile in _PROFILE.items():
        for _ in range(50):
            values = [max(round(float(rng.normal(m, s)), 1), 0.1) for m, s in profile]
            rows.append(values + [str(rng.choice(["north", "south", "coastal"])), species])
    df = pd.DataFrame(rows, columns=_FEATURES + ["habitat", "species"])
    for col, idx in [("sepal_width", 12), ("sepal_width", 77), ("petal_length", 33),
                     ("petal_width", 101), ("sepal_length", 64), ("petal_width", 140)]:
        df.loc[idx, col] = np.nan
    df.loc[[20, 120], "habitat"] = np.nan
    return pd.concat([df, df.iloc[[5, 60, 110]]], ignore_index=True)


def demo_dataset() -> pd.DataFrame:
    """Fake Iris-like dataset (153 x 6) for the design preview."""
    return _iris_like()


# ===========================================================================
# Mirror of modules/preprocessing.py (registry with fake, simplistic techniques)
# ===========================================================================
def _need(columns: list[str] | None) -> list[str]:
    if not columns:
        raise ValueError("Select at least one column to apply this technique.")
    return list(columns)


def _missing(df, strategy="Mean", columns=None):
    out = df.copy()
    cols = columns or [c for c in out.columns if out[c].isna().any()]
    if strategy == "Drop rows":
        return out.dropna(subset=cols).reset_index(drop=True)
    for c in cols:
        if pd.api.types.is_numeric_dtype(out[c]) and strategy in ("Mean", "Median"):
            out[c] = out[c].fillna(out[c].mean() if strategy == "Mean" else out[c].median())
        else:
            mode = out[c].mode()
            out[c] = out[c].fillna(mode.iloc[0] if len(mode) else "")
    return out


def _dups(df, keep="first"):
    return df.drop_duplicates(keep=keep).reset_index(drop=True)


def _minmax(df, columns=None, feature_range="0 to 1"):
    out, (lo, hi) = df.copy(), ((0.0, 1.0) if feature_range == "0 to 1" else (-1.0, 1.0))
    for c in _need(columns):
        span = (out[c].max() - out[c].min()) or 1.0
        out[c] = ((out[c] - out[c].min()) / span * (hi - lo) + lo).round(4)
    return out


def _zscore(df, columns=None):
    out = df.copy()
    for c in _need(columns):
        out[c] = ((out[c] - out[c].mean()) / (out[c].std() or 1.0)).round(4)
    return out


def _discretize(df, columns=None, bins=4, strategy="Equal width"):
    out, labels = df.copy(), [f"bin {i + 1}" for i in range(int(bins))]
    for c in _need(columns):
        cut = pd.qcut(out[c], int(bins), labels=labels, duplicates="drop") \
            if strategy == "Equal frequency" else pd.cut(out[c], int(bins), labels=labels)
        out[c] = cut.astype("object")
    return out


def _encode(df, columns=None, method="Label encoding"):
    cols = _need(columns)
    if method == "One-hot encoding":
        return pd.get_dummies(df, columns=cols, dtype=int)
    out = df.copy()
    for c in cols:
        codes, _ = pd.factorize(out[c])
        out[c] = np.where(codes < 0, np.nan, codes)
    return out


def _drop(df, columns=None):
    cols = _need(columns)
    if len(cols) >= df.shape[1]:
        raise ValueError("You cannot drop every column of the dataset.")
    return df.drop(columns=cols)


_COLS_ALL_NUM = {"name": "columns", "label": "Numeric columns", "widget": "multiselect",
                 "options_from": "numeric_columns", "default": "__all__"}

PREPROCESSING_OPS: list[dict[str, Any]] = [
    {"id": "missing_values", "label": "Handle missing values",
     "description": "Fill empty cells with a statistic, or drop the incomplete rows.",
     "category": "Cleaning", "icon": ":material/healing:", "apply": _missing,
     "params": [{"name": "strategy", "label": "Strategy", "widget": "selectbox",
                 "options": ["Mean", "Median", "Most frequent", "Drop rows"], "default": "Mean"},
                {"name": "columns", "label": "Columns", "widget": "multiselect",
                 "options_from": "columns", "default": [],
                 "help": "Leave empty to treat every column that has missing values."}]},
    {"id": "remove_duplicates", "label": "Remove duplicates",
     "description": "Delete rows that are exact copies of another row.",
     "category": "Cleaning", "icon": ":material/content_copy:", "apply": _dups,
     "params": [{"name": "keep", "label": "Occurrence to keep", "widget": "radio",
                 "options": ["first", "last"], "default": "first"}]},
    {"id": "minmax", "label": "Min-max normalization",
     "description": "Rescale numeric attributes to a fixed range.",
     "category": "Scaling", "icon": ":material/straighten:", "apply": _minmax,
     "params": [dict(_COLS_ALL_NUM),
                {"name": "feature_range", "label": "Target range", "widget": "radio",
                 "options": ["0 to 1", "-1 to 1"], "default": "0 to 1"}]},
    {"id": "zscore", "label": "Z-score standardization",
     "description": "Center numeric attributes on 0 with a standard deviation of 1.",
     "category": "Scaling", "icon": ":material/functions:", "apply": _zscore,
     "params": [dict(_COLS_ALL_NUM)]},
    {"id": "discretization", "label": "Discretization",
     "description": "Split continuous values into a fixed number of intervals.",
     "category": "Transformation", "icon": ":material/bar_chart:", "apply": _discretize,
     "params": [{**_COLS_ALL_NUM, "default": []},
                {"name": "bins", "label": "Number of bins", "widget": "slider",
                 "min": 2, "max": 10, "step": 1, "default": 4},
                {"name": "strategy", "label": "Binning strategy", "widget": "selectbox",
                 "options": ["Equal width", "Equal frequency"], "default": "Equal width"}]},
    {"id": "encoding", "label": "Categorical encoding",
     "description": "Convert text categories into numbers that models can use.",
     "category": "Transformation", "icon": ":material/tag:", "apply": _encode,
     "params": [{"name": "columns", "label": "Categorical columns", "widget": "multiselect",
                 "options_from": "categorical_columns", "default": [],
                 "help": "Usually you do not encode the target column."},
                {"name": "method", "label": "Method", "widget": "radio",
                 "options": ["Label encoding", "One-hot encoding"], "default": "Label encoding"}]},
    {"id": "drop_columns", "label": "Drop columns",
     "description": "Remove attributes that are irrelevant or leak the answer.",
     "category": "Feature selection", "icon": ":material/delete_sweep:", "apply": _drop,
     "params": [{"name": "columns", "label": "Columns to drop", "widget": "multiselect",
                 "options_from": "columns", "default": []}]},
]


# ===========================================================================
# Mirror of modules/classifiers.py
# ===========================================================================
_DEPTH = {"name": "max_depth", "label": "Max depth", "widget": "slider",
          "min": 1, "max": 20, "step": 1, "default": 5}
_SPLIT = {"name": "min_samples_split", "label": "Min samples to split", "widget": "slider",
          "min": 2, "max": 20, "step": 1, "default": 2}

MODELS: list[dict[str, Any]] = [
    {"id": "knn", "label": "K-Nearest Neighbors", "short": "KNN", "family": "Instance-based",
     "description": "Predicts the majority class among the k closest training instances.",
     "icon": ":material/hub:", "is_tree": False,
     "params": [{"name": "k", "label": "Neighbors (k)", "widget": "slider",
                 "min": 1, "max": 25, "step": 1, "default": 5},
                {"name": "metric", "label": "Distance metric", "widget": "selectbox",
                 "options": ["euclidean", "manhattan", "minkowski"], "default": "euclidean"},
                {"name": "weights", "label": "Vote weighting", "widget": "radio",
                 "options": ["uniform", "distance"], "default": "uniform"}]},
    {"id": "naive_bayes", "label": "Naive Bayes", "short": "Naive Bayes", "family": "Probabilistic",
     "description": "Applies Bayes' theorem assuming attributes are independent given the class.",
     "icon": ":material/percent:", "is_tree": False,
     "params": [{"name": "variant", "label": "Variant", "widget": "selectbox",
                 "options": ["Gaussian", "Multinomial"], "default": "Gaussian",
                 "help": "Gaussian for continuous attributes, Multinomial for counts / encoded categories."},
                {"name": "alpha", "label": "Smoothing (alpha)", "widget": "slider",
                 "min": 0.0, "max": 2.0, "step": 0.1, "default": 1.0}]},
    {"id": "c45", "label": "C4.5 Decision Tree", "short": "C4.5", "family": "Decision tree",
     "description": "Splits on the attribute with the highest gain ratio.",
     "icon": ":material/account_tree:", "is_tree": True,
     "params": [dict(_DEPTH), dict(_SPLIT),
                {"name": "pruning", "label": "Post-pruning", "widget": "checkbox", "default": True}]},
    {"id": "cart", "label": "CART Decision Tree", "short": "CART", "family": "Decision tree",
     "description": "Binary splits chosen with the Gini index.",
     "icon": ":material/park:", "is_tree": True,
     "params": [{"name": "criterion", "label": "Split criterion", "widget": "selectbox",
                 "options": ["gini", "entropy"], "default": "gini"},
                dict(_DEPTH), dict(_SPLIT),
                {"name": "min_samples_leaf", "label": "Min samples per leaf", "widget": "slider",
                 "min": 1, "max": 20, "step": 1, "default": 1}]},
]


def _tree_dot(title: str, depth: int | None) -> str:
    leaf = 'fillcolor="#C6F04A"'
    lines = [
        "digraph tree {",
        f'graph [bgcolor="transparent" label="{title}" labelloc=t fontname="Inter" '
        'fontsize=12 fontcolor="#55606D" nodesep=0.35 ranksep=0.45];',
        'node [shape=box style="rounded,filled" fontname="Inter" fontsize=11 color="#55606D" '
        'fillcolor="#FFFFFF" fontcolor="#101114"];',
        'edge [color="#55606D" fontname="Inter" fontsize=10 fontcolor="#55606D" arrowsize=0.6];',
        'n0 [label="petal_length <= 2.45\\nsamples = 120"];',
        f'n1 [label="class = setosa\\nsamples = 40" {leaf}];',
        'n2 [label="petal_width <= 1.75\\nsamples = 80"];',
        'n0 -> n1 [label="True"]; n0 -> n2 [label="False"];',
    ]
    if (depth or 3) <= 2:
        lines += [f'n3 [label="class = versicolor\\nsamples = 44" {leaf}];',
                  f'n4 [label="class = virginica\\nsamples = 36" {leaf}];']
    else:
        lines += ['n3 [label="petal_length <= 4.95\\nsamples = 44"];',
                  'n4 [label="petal_length <= 4.85\\nsamples = 36"];',
                  f'n5 [label="class = versicolor\\nsamples = 39" {leaf}];',
                  f'n6 [label="class = virginica\\nsamples = 5" {leaf}];',
                  f'n7 [label="class = versicolor\\nsamples = 3" {leaf}];',
                  f'n8 [label="class = virginica\\nsamples = 33" {leaf}];',
                  "n3 -> n5; n3 -> n6; n4 -> n7; n4 -> n8;"]
    return "\n".join(lines + ["n2 -> n3; n2 -> n4;", "}"])


def train_model(model_id: str, df: pd.DataFrame, target: str, params: dict[str, Any],
                test_size: float) -> dict[str, Any]:
    random_state = 42
    spec = next(m for m in MODELS if m["id"] == model_id)
    y = df[target].dropna().astype(str)
    classes = sorted(y.unique().tolist())
    if len(classes) < 2:
        raise ValueError("The target column needs at least two different classes.")
    start = time.perf_counter()
    time.sleep(0.4)
    n_test = max(1, int(round(len(y) * test_size)))
    y_test = y.sample(n=n_test, random_state=random_state).tolist()
    acc = {"knn": 0.96, "naive_bayes": 0.93, "c45": 0.90, "cart": 0.94}[model_id]
    if (params.get("max_depth") or 9) < 3:
        acc -= 0.12
    rng = np.random.default_rng(random_state + len(model_id))
    y_pred = list(y_test)
    n_err = max(1, int(round((1 - acc) * n_test))) if n_test >= 10 else 0
    for i in rng.choice(n_test, size=min(n_err, n_test), replace=False):
        y_pred[i] = str(rng.choice([c for c in classes if c != y_pred[i]]))
    return {"model_id": model_id, "label": spec["label"],
            "model": {"model_id": model_id, "fitted": {"demo": True, "classes": classes}},
            "classes": classes, "features": [str(c) for c in df.columns if c != target],
            "y_test": y_test, "y_pred": y_pred, "n_train": len(y) - n_test, "n_test": n_test,
            "params": dict(params), "train_time_s": round(time.perf_counter() - start, 2),
            "tree_dot": _tree_dot(spec["label"], params.get("max_depth")) if spec["is_tree"] else None,
            "trained_at": datetime.now().strftime("%H:%M:%S")}


def predict_one(model: Any, input_row: dict[str, Any]) -> dict[str, Any]:
    classes = list(model["fitted"].get("classes", ["class A", "class B"]))
    seed = int(hashlib.md5(repr(sorted(input_row.items())).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    petal = input_row.get("petal_length")
    if isinstance(petal, (int, float)) and {"setosa", "versicolor", "virginica"} <= set(classes):
        winner = "setosa" if petal < 2.5 else "versicolor" if petal < 4.9 else "virginica"
    else:
        winner = classes[int(rng.integers(len(classes)))]
    raw = rng.dirichlet(np.ones(len(classes)) * 0.6)
    raw[classes.index(winner)] += 1.6
    probs = sorted(zip(classes, raw / raw.sum()), key=lambda kv: kv[1], reverse=True)
    return {"label": winner, "probabilities": {c: round(float(p), 4) for c, p in probs}}


# ===========================================================================
# Mirror of modules/evaluation.py
# ===========================================================================
def compute_metrics(y_true: list[Any], y_pred: list[Any], labels: list[str]) -> dict[str, Any]:
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(map(str, y_true), map(str, y_pred)):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    rows = []
    for i in range(len(labels)):
        prec = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = cm[i, i] / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"Precision": prec, "Recall": rec, "F1-score": f1, "Support": int(cm[i].sum())})
    report = pd.DataFrame(rows, index=labels)
    total = cm.sum()
    return {"accuracy": float(np.trace(cm) / total) if total else 0.0,
            "precision": float(report["Precision"].mean()), "recall": float(report["Recall"].mean()),
            "f1": float(report["F1-score"].mean()), "labels": list(labels),
            "confusion_matrix": cm.tolist(), "report": report}


# ===========================================================================
# Mirror of modules/prediction.py
# ===========================================================================
def input_schema(df: pd.DataFrame, features: list[str]) -> list[dict[str, Any]]:
    fields = []
    for f in features:
        s = df[f]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            is_int = pd.api.types.is_integer_dtype(s)
            med = s.median()
            fields.append({"name": f, "kind": "numeric", "integer": is_int,
                           "default": int(med) if is_int else round(float(med), 3),
                           "min": s.min(), "max": s.max(), "step": 1 if is_int else 0.1})
        else:
            opts = sorted(s.dropna().astype(str).unique().tolist()) or ["-"]
            mode = s.dropna().astype(str).mode()
            fields.append({"name": f, "kind": "categorical", "options": opts,
                           "default": mode.iloc[0] if len(mode) else opts[0]})
    return fields


def predict_instance(train_result: dict[str, Any], input_row: dict[str, Any]) -> dict[str, Any]:
    out = predict_one(train_result["model"], input_row)
    return {**out, "confidence": out["probabilities"].get(out["label"], 1.0)}
