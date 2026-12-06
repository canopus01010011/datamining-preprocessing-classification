"""
modules/evaluation.py - classification metrics.

Owner: Evaluation / prediction teammate.
Called by: views/modeling.py, right after each model is trained. The
Evaluation page then reads the stored result (metric cards, confusion
matrix, classification report, model comparison).

Never rename these functions or change their signatures without telling
the interface owner.
"""

from __future__ import annotations

from typing import Any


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
        "labels":    list[str]         same as `labels`
        "confusion_matrix": list[list[int]]  shape (k, k), rows = TRUE class,
                            columns = PREDICTED class, both in `labels` order
        "report":    pandas.DataFrame  shape (k, 4), index = class labels,
                     columns = ["Precision", "Recall", "F1-score", "Support"]
                     (floats in [0, 1]; Support as int)

    The interface ranks models itself (macro F1, then accuracy) for the
    comparison chart, the table and the BEST badge.
    """
    raise NotImplementedError("TODO (teammate): compute accuracy, precision, recall, F1, confusion matrix and report")
