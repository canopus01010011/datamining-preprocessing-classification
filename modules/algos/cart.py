"""
modules/algos/cart.py - CART Decision Tree (Classification And Regression Trees).

Owner: CART part taken by Amira Senouci (evaluation / prediction teammate).
Only this file holds the CART logic.
Called by: the dispatchers in modules/classifiers.py (never by the UI directly).

Never rename these functions or change their signatures without telling
the interface owner.

Why an own implementation?
--------------------------
scikit-learn's DecisionTreeClassifier is already a CART, but using it as a
black box teaches nothing. This file builds the tree itself, the way it is
taught in the course (Breiman et al., 1984):

1. Start with all the training rows in the root node.
2. For every feature and every candidate threshold t, split the rows into
   LEFT (x <= t) and RIGHT (x > t). CART only makes BINARY splits, even when
   a feature has many values (C4.5 makes one branch per value instead).
3. Measure the impurity of each child with the Gini index
        Gini(D) = 1 - sum_c p_c^2        (0 = pure node, max = 1 - 1/k)
   and keep the split that minimises the weighted impurity of the children
        Gini_split = |L|/|D| * Gini(L) + |R|/|D| * Gini(R)
   i.e. that maximises the impurity decrease Gini(D) - Gini_split.
4. Repeat recursively on both children until a stopping rule holds:
   the node is pure, max_depth is reached, the node has fewer than
   min_samples_split rows, no split leaves at least min_samples_leaf rows on
   each side, or no split decreases the impurity.
5. A leaf predicts the majority class of its rows; its class proportions are
   the probabilities returned by predict_proba().

Candidate thresholds are the midpoints between two consecutive DISTINCT
sorted values of the feature, so a numeric column with m distinct values has
m - 1 candidates. For speed, all the candidates of a feature are scored at
once with cumulative class counts (numpy), instead of re-counting the rows
for each threshold: one sort per feature and per node, O(n log n).

The entropy criterion (information gain, as in ID3) is offered too, so the
two impurity measures can be compared on the same data. The result is
validated against sklearn.tree.DecisionTreeClassifier in
tests/test_cart.py (same accuracy on the same split).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

CRITERIA = ["gini", "entropy"]

PARAMS: list[dict[str, Any]] = [
    {"name": "criterion", "label": "Split criterion", "widget": "selectbox",
     "options": CRITERIA, "default": "gini",
     "help": "gini: CART's impurity measure, 1 - sum(p²). entropy: information gain, "
             "-sum(p·log2 p). Both usually give very similar trees."},
    {"name": "max_depth", "label": "Max depth", "widget": "slider",
     "min": 1, "max": 20, "step": 1, "default": 5,
     "help": "Longest path from the root to a leaf. Small = simple tree (may underfit), "
             "large = detailed tree (may overfit)."},
    {"name": "min_samples_split", "label": "Min samples to split", "widget": "slider",
     "min": 2, "max": 50, "step": 1, "default": 2,
     "help": "A node with fewer rows than this becomes a leaf (pre-pruning)."},
    {"name": "min_samples_leaf", "label": "Min samples per leaf", "widget": "slider",
     "min": 1, "max": 30, "step": 1, "default": 1,
     "help": "Each child of a split must keep at least this many rows (pre-pruning)."},
]


# ===========================================================================
# Data structures
# ===========================================================================
@dataclass
class Node:
    """One node of the tree. A leaf has feature = None."""
    counts: np.ndarray                 # number of training rows of each class
    impurity: float
    depth: int
    feature: int | None = None         # index of the split feature (internal node)
    threshold: float | None = None     # go LEFT when x[feature] <= threshold
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None

    @property
    def n_samples(self) -> int:
        return int(self.counts.sum())

    @property
    def proba(self) -> np.ndarray:
        return self.counts / self.counts.sum()


@dataclass
class CARTModel:
    """The fitted tree plus everything needed to use it again."""
    root: Node
    features: list[str]
    classes: list[str]
    params: dict[str, Any]
    n_nodes: int = 0
    n_leaves: int = 0
    depth: int = 0
    feature_importances: dict[str, float] = field(default_factory=dict)


# ===========================================================================
# Impurity measures (vectorised: one row of `counts` per candidate split)
# ===========================================================================
def gini(counts: np.ndarray) -> np.ndarray:
    """Gini index of each row of class counts: 1 - sum_c p_c^2."""
    counts = np.atleast_2d(counts).astype(float)
    n = counts.sum(axis=1, keepdims=True)
    p = np.divide(counts, n, out=np.zeros_like(counts), where=n > 0)
    return 1.0 - (p ** 2).sum(axis=1)


def entropy(counts: np.ndarray) -> np.ndarray:
    """Shannon entropy (bits) of each row of class counts: -sum_c p_c log2 p_c."""
    counts = np.atleast_2d(counts).astype(float)
    n = counts.sum(axis=1, keepdims=True)
    p = np.divide(counts, n, out=np.zeros_like(counts), where=n > 0)
    logp = np.log2(p, out=np.zeros_like(p), where=p > 0)   # 0 * log 0 = 0
    return -(p * logp).sum(axis=1)


IMPURITY = {"gini": gini, "entropy": entropy}


# ===========================================================================
# Split search
# ===========================================================================
def best_split(X: np.ndarray, y: np.ndarray, n_classes: int, criterion: str,
               min_samples_leaf: int) -> tuple[int, float, float] | None:
    """Best binary split of the rows (X, y).

    Returns (feature index, threshold, weighted child impurity), or None when
    no valid split exists. y holds class indices 0..n_classes-1.
    """
    n, n_features = X.shape
    impurity_fn = IMPURITY[criterion]
    onehot = np.eye(n_classes, dtype=float)[y]           # (n, k)
    total = onehot.sum(axis=0)                           # class counts of the node

    best: tuple[int, float, float] | None = None
    for j in range(n_features):
        order = np.argsort(X[:, j], kind="mergesort")
        x_sorted = X[order, j]
        # left_counts[i] = class counts of the i + 1 first rows (split after row i)
        left_counts = np.cumsum(onehot[order], axis=0)[:-1]          # (n - 1, k)
        right_counts = total - left_counts
        n_left = np.arange(1, n)
        n_right = n - n_left

        # A threshold is only possible between two DIFFERENT values, and both
        # children must keep at least min_samples_leaf rows.
        valid = (x_sorted[:-1] < x_sorted[1:]) & (n_left >= min_samples_leaf) \
            & (n_right >= min_samples_leaf)
        if not valid.any():
            continue

        weighted = (n_left * impurity_fn(left_counts) + n_right * impurity_fn(right_counts)) / n
        weighted = np.where(valid, weighted, np.inf)
        i = int(np.argmin(weighted))                     # first minimum: stable on ties
        if best is None or weighted[i] < best[2] - 1e-12:
            threshold = float((x_sorted[i] + x_sorted[i + 1]) / 2.0)
            best = (j, threshold, float(weighted[i]))
    return best


def _grow(X: np.ndarray, y: np.ndarray, depth: int, cfg: dict[str, Any],
          n_classes: int, importances: np.ndarray, n_total: int) -> Node:
    """Recursive construction of the tree (top-down, greedy)."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    impurity = float(IMPURITY[cfg["criterion"]](counts)[0])
    node = Node(counts=counts, impurity=impurity, depth=depth)

    # ---- stopping rules (pre-pruning) ------------------------------------
    if (impurity == 0.0                                  # pure node
            or depth >= cfg["max_depth"]
            or len(y) < cfg["min_samples_split"]
            or len(y) < 2 * cfg["min_samples_leaf"]):
        return node

    split = best_split(X, y, n_classes, cfg["criterion"], cfg["min_samples_leaf"])
    if split is None:
        return node
    j, threshold, child_impurity = split
    gain = impurity - child_impurity
    if gain <= 1e-12:                                    # the split does not help
        return node

    # Feature importance = total impurity decrease brought by the feature,
    # weighted by the share of rows reaching the node (normalised later).
    importances[j] += len(y) / n_total * gain

    mask = X[:, j] <= threshold
    node.feature, node.threshold = j, threshold
    node.left = _grow(X[mask], y[mask], depth + 1, cfg, n_classes, importances, n_total)
    node.right = _grow(X[~mask], y[~mask], depth + 1, cfg, n_classes, importances, n_total)
    return node


# ===========================================================================
# Helpers
# ===========================================================================
def _check_params(params: dict[str, Any]) -> dict[str, Any]:
    cfg = {
        "criterion": str(params.get("criterion", "gini")),
        "max_depth": int(params.get("max_depth", 5)),
        "min_samples_split": int(params.get("min_samples_split", 2)),
        "min_samples_leaf": int(params.get("min_samples_leaf", 1)),
    }
    if cfg["criterion"] not in CRITERIA:
        raise ValueError(f"Unknown split criterion '{cfg['criterion']}'. Choose gini or entropy.")
    if cfg["max_depth"] < 1:
        raise ValueError("Max depth must be at least 1.")
    if cfg["min_samples_split"] < 2:
        raise ValueError("Min samples to split must be at least 2.")
    if cfg["min_samples_leaf"] < 1:
        raise ValueError("Min samples per leaf must be at least 1.")
    return cfg


def _to_matrix(X: pd.DataFrame, features: list[str] | None = None) -> np.ndarray:
    """Numeric float matrix, with friendly errors for text or missing values."""
    if X is None or len(X) == 0:
        raise ValueError("The feature table is empty.")
    if features is not None:
        missing = [f for f in features if f not in X.columns]
        if missing:
            raise ValueError(f"Missing feature column(s): {', '.join(missing)}.")
        X = X[features]
    bad = [str(c) for c in X.columns
           if not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]))]
    if bad:
        raise ValueError(
            f"CART needs numeric features, but these columns contain text: {', '.join(bad)}. "
            "Encode them on the Preprocessing step (label or one-hot encoding).")
    matrix = X.to_numpy(dtype=float)
    if np.isnan(matrix).any():
        raise ValueError("Missing values remain in the features. Handle them on the "
                         "Preprocessing step first.")
    return matrix


def _stats(node: Node) -> tuple[int, int, int]:
    """(number of nodes, number of leaves, depth) of the subtree."""
    if node.is_leaf:
        return 1, 1, node.depth
    ln, ll, ld = _stats(node.left)
    rn, rl, rd = _stats(node.right)
    return 1 + ln + rn, ll + rl, max(ld, rd)


def _leaf_of(node: Node, row: np.ndarray) -> Node:
    """Walk down the tree for one row until a leaf is reached."""
    while not node.is_leaf:
        node = node.left if row[node.feature] <= node.threshold else node.right
    return node


# ===========================================================================
# Public API (contract with modules/classifiers.py)
# ===========================================================================
def train(X_train: pd.DataFrame, y_train: pd.Series, params: dict[str, Any]) -> Any:
    """Fit the model.

    Parameters
    ----------
    X_train : pd.DataFrame   shape (n_train, n_features), feature columns only
    y_train : pd.Series      length n_train, class labels as str
    params : dict            {"criterion": "gini" | "entropy", "max_depth": int,
                              "min_samples_split": int, "min_samples_leaf": int}

    Returns
    -------
    CARTModel
        The fitted model object. It is stored by the interface and passed
        back unchanged to predict() / predict_proba() / export_tree().
    """
    cfg = _check_params(params)
    features = [str(c) for c in X_train.columns]
    X = _to_matrix(X_train)
    y_str = pd.Series(y_train).astype(str).to_numpy()
    if len(y_str) != len(X):
        raise ValueError("X_train and y_train do not have the same number of rows.")
    classes = sorted(set(y_str.tolist()))
    if len(classes) < 2:
        raise ValueError("The training set contains a single class: there is nothing to learn.")
    y = np.searchsorted(classes, y_str)                  # class label -> index

    importances = np.zeros(len(features))
    root = _grow(X, y, 0, cfg, len(classes), importances, len(y))
    n_nodes, n_leaves, depth = _stats(root)
    if importances.sum() > 0:
        importances = importances / importances.sum()

    return CARTModel(root=root, features=features, classes=classes, params=cfg,
                     n_nodes=n_nodes, n_leaves=n_leaves, depth=depth,
                     feature_importances={f: float(v) for f, v in zip(features, importances)})


def predict_proba(model: Any, X: pd.DataFrame) -> pd.DataFrame:
    """Class probabilities for every row of X.

    The probability of class c is the share of c among the training rows of
    the leaf the row falls into.

    Returns
    -------
    pd.DataFrame, shape (len(X), n_classes), columns = class labels (str),
    each row summing to 1.
    """
    matrix = _to_matrix(X, model.features)
    proba = np.vstack([_leaf_of(model.root, row).proba for row in matrix])
    return pd.DataFrame(proba, columns=list(model.classes), index=X.index)


def predict(model: Any, X: pd.DataFrame) -> list[str]:
    """Predict the class of every row of X (majority class of its leaf).

    Parameters
    ----------
    X : pd.DataFrame   same feature columns, same order as X_train

    Returns
    -------
    list[str], length len(X), one class label per row.
    """
    matrix = _to_matrix(X, model.features)
    return [model.classes[int(np.argmax(_leaf_of(model.root, row).counts))] for row in matrix]


def decision_path(model: Any, row: dict[str, Any]) -> list[str]:
    """The rules followed by one instance, from the root to its leaf.

    Used by the Prediction page to explain WHY CART chose a class.
    """
    values = np.array([float(row[f]) for f in model.features])
    node, steps = model.root, []
    while not node.is_leaf:
        name = model.features[node.feature]
        if values[node.feature] <= node.threshold:
            steps.append(f"{name} = {values[node.feature]:g} ≤ {node.threshold:.4g}")
            node = node.left
        else:
            steps.append(f"{name} = {values[node.feature]:g} > {node.threshold:.4g}")
            node = node.right
    winner = model.classes[int(np.argmax(node.counts))]
    steps.append(f"Leaf: {node.n_samples} training rows, majority class '{winner}'")
    return steps


def export_tree(model: Any, feature_names: list[str], class_names: list[str]) -> str:
    """Describe the fitted tree for the interface's tree drawing.

    Returns
    -------
    str
        A Graphviz DOT string ("digraph { ... }"). Internal nodes show their
        split rule, the impurity and the number of rows; leaves show the
        predicted class (filled in Lime). Rendered in the browser by
        st.graphviz_chart (no system Graphviz install needed).
    """
    names = list(feature_names) if feature_names else list(model.features)
    classes = list(class_names) if class_names else list(model.classes)
    crit = model.params.get("criterion", "gini")
    lines = ["digraph CART {",
             '  graph [rankdir=TB, nodesep=0.25, ranksep=0.35];',
             '  node [shape=box, style="rounded,filled", fontname="Helvetica", '
             'fontsize=10, color="#1F2328", fillcolor="#FFFFFF"];',
             '  edge [fontname="Helvetica", fontsize=9, color="#6B7280"];']
    counter = [0]

    def esc(text: str) -> str:
        return str(text).replace("\\", "\\\\").replace('"', '\\"')

    def visit(node: Node) -> int:
        nid = counter[0]
        counter[0] += 1
        counts = ", ".join(str(int(c)) for c in node.counts)
        if node.is_leaf:
            label = (f"class = {esc(classes[int(np.argmax(node.counts))])}\\n"
                     f"{crit} = {node.impurity:.3f}\\nsamples = {node.n_samples}\\n[{counts}]")
            lines.append(f'  n{nid} [label="{label}", fillcolor="#D9F99D"];')
        else:
            label = (f"{esc(names[node.feature])} <= {node.threshold:.4g}\\n"
                     f"{crit} = {node.impurity:.3f}\\nsamples = {node.n_samples}\\n[{counts}]")
            lines.append(f'  n{nid} [label="{label}"];')
            left_id = visit(node.left)
            right_id = visit(node.right)
            lines.append(f'  n{nid} -> n{left_id} [label="yes"];')
            lines.append(f'  n{nid} -> n{right_id} [label="no"];')
        return nid

    visit(model.root)
    lines.append("}")
    return "\n".join(lines)
