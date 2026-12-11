"""
modules/evaluation.py - classification metrics.

Owner: Evaluation / prediction teammate (Amira Senouci).
Called by: views/modeling.py, right after each model is trained. The
Evaluation page then reads the stored result (metric cards, confusion
matrix, classification report, model comparison).

Never rename these functions or change their signatures without telling
the interface owner.

How the metrics are obtained
----------------------------
Everything is derived from ONE object: the confusion matrix M, where
M[i][j] = number of test rows whose TRUE class is labels[i] and whose
PREDICTED class is labels[j]. For each class c (one-vs-rest view):

    TP_c = M[c][c]                    predicted c and really c
    FP_c = sum of column c - TP_c     predicted c but really another class
    FN_c = sum of row c    - TP_c     really c but predicted another class

    precision_c = TP_c / (TP_c + FP_c)    "when the model says c, is it right?"
    recall_c    = TP_c / (TP_c + FN_c)    "of all the real c, how many were found?"
    F1_c        = 2 * P * R / (P + R)     harmonic mean of precision and recall
    support_c   = TP_c + FN_c             number of real c in the test set

    accuracy    = trace(M) / total        share of correct predictions

Macro average = plain mean over the classes: every class weighs the same,
so a model that ignores a small class is penalised (this is why the
interface ranks the models by macro F1 rather than accuracy).

A ratio whose denominator is 0 (for example a class never predicted) is set
to 0, the same convention as scikit-learn's zero_division=0. The results
are checked against sklearn.metrics in tests/test_evaluation_prediction.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

REPORT_COLUMNS = ["Precision", "Recall", "F1-score", "Support"]


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Element-wise num / den, with 0 wherever den == 0 (no warning, no NaN)."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.zeros_like(num, dtype=float)
    np.divide(num, den, out=out, where=den != 0)
    return out


def confusion_matrix(y_true: list[Any], y_pred: list[Any], labels: list[str]) -> np.ndarray:
    """Build the k x k confusion matrix by counting (rows = true, columns = predicted).

    A label that is not in `labels` cannot be placed in the matrix, so it
    raises a ValueError instead of being silently ignored.
    """
    index = {lab: i for i, lab in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        t, p = str(t), str(p)
        if t not in index or p not in index:
            unknown = t if t not in index else p
            raise ValueError(f"The label '{unknown}' is not one of the known classes "
                             f"({', '.join(labels)}).")
        matrix[index[t], index[p]] += 1
    return matrix


def per_class_scores(matrix: np.ndarray) -> dict[str, np.ndarray]:
    """TP / FP / FN, precision, recall, F1 and support of every class."""
    tp = np.diag(matrix).astype(float)
    fp = matrix.sum(axis=0) - tp           # column total minus the diagonal
    fn = matrix.sum(axis=1) - tp           # row total minus the diagonal
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    support = matrix.sum(axis=1).astype(int)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1, "support": support}


def compute_metrics(y_true: list[Any], y_pred: list[Any], labels: list[str]) -> dict[str, Any]:
    """Score the predictions of one model on its test set.

    Parameters
    ----------
    y_true : list   true labels of the test set (train_model()["y_test"])
    y_pred : list   predicted labels, same length and order (train_model()["y_pred"])
    labels : list[str]   class labels in the order to use for the matrix
                         (train_model()["classes"])

    Returns
    -------
    dict with EXACTLY these keys:
        "accuracy":  float in [0, 1]
        "precision": float in [0, 1]   macro average
        "recall":    float in [0, 1]   macro average
        "f1":        float in [0, 1]   macro average
        "labels":    list[str]         same as `labels` (plus, at the end, any
                                       class found only in y_true / y_pred)
        "confusion_matrix": list[list[int]]  shape (k, k), rows = TRUE class,
                            columns = PREDICTED class, both in `labels` order
        "report":    pandas.DataFrame  shape (k, 4), index = class labels,
                     columns = ["Precision", "Recall", "F1-score", "Support"]
                     (floats in [0, 1]; Support as int)

    The interface ranks models itself (macro F1, then accuracy) for the
    comparison chart, the table and the BEST badge.
    """
    # ---- 1. check the inputs ------------------------------------------------
    y_true = [str(v) for v in (y_true or [])]
    y_pred = [str(v) for v in (y_pred or [])]
    labels = [str(v) for v in (labels or [])]
    if not y_true:
        raise ValueError("The test set is empty: there is nothing to evaluate.")
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} labels but y_pred has {len(y_pred)}. "
                         "They must have the same length.")
    if not labels:
        # Fallback: every class seen in the true or predicted labels, sorted.
        labels = sorted(set(y_true) | set(y_pred))
    if len(set(labels)) != len(labels):
        raise ValueError("The list of class labels contains duplicates.")
    # A class can be missing from the training split but present in the test
    # split (tiny datasets). It is appended at the end instead of crashing.
    labels = labels + sorted((set(y_true) | set(y_pred)) - set(labels))

    # ---- 2. confusion matrix, then everything derived from it -------------
    matrix = confusion_matrix(y_true, y_pred, labels)
    scores = per_class_scores(matrix)
    accuracy = float(np.trace(matrix) / matrix.sum())

    # Macro average: mean over the classes that exist in the test set or were
    # predicted. A label from the training classes that appears in neither
    # (possible with a very small test set) would only add an artificial 0.
    present = (scores["support"] > 0) | (matrix.sum(axis=0) > 0)
    if not present.any():
        present = np.ones(len(labels), dtype=bool)

    report = pd.DataFrame({
        "Precision": scores["precision"],
        "Recall": scores["recall"],
        "F1-score": scores["f1"],
        "Support": scores["support"],
    }, index=pd.Index(labels, name=None))[REPORT_COLUMNS]
    report["Support"] = report["Support"].astype(int)

    return {
        "accuracy": accuracy,
        "precision": float(scores["precision"][present].mean()),
        "recall": float(scores["recall"][present].mean()),
        "f1": float(scores["f1"][present].mean()),
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "report": report,
    }


def weighted_scores(metrics: dict[str, Any]) -> dict[str, float]:
    """Support-weighted precision / recall / F1, from a compute_metrics() result.

    Weighted average = sum(score_c * support_c) / total: big classes weigh
    more. Used by the run history; it is close to accuracy on balanced data
    and close to the majority class score on unbalanced data.
    """
    report: pd.DataFrame = metrics["report"]
    support = report["Support"].to_numpy(dtype=float)
    total = support.sum()
    if total == 0:
        return {"precision_w": 0.0, "recall_w": 0.0, "f1_w": 0.0}
    return {
        "precision_w": float((report["Precision"].to_numpy() * support).sum() / total),
        "recall_w": float((report["Recall"].to_numpy() * support).sum() / total),
        "f1_w": float((report["F1-score"].to_numpy() * support).sum() / total),
    }
