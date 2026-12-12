"""
modules/algos/naive_bayes.py - Naive Bayes, the two variants seen in TP 2:

    GaussianNB     continuous numeric features, P(x_i | C) is a normal law
                   fitted per class (mean, variance).
    CategoricalNB  discrete features coded 0, 1, ..., K-1 (Label encoding),
                   P(x_i = k | C) is a smoothed frequency (Laplace when alpha = 1).

Both predict argmax_C  P(C) * prod_i P(x_i | C).

Owner: Naive Bayes teammate. Only you edit this file.
Called by: the dispatchers in modules/classifiers.py (never by the UI directly).
The train / test split and every preprocessing step are done before, in
modules/pipeline.py: this file only receives the already prepared matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB, GaussianNB

VARIANTS: tuple[str, str] = ("GaussianNB", "CategoricalNB")
VAR_SMOOTHING = ["1e-12", "1e-9", "1e-6", "1e-3", "1e-1"]

PARAMS: list[dict[str, Any]] = [
    {"name": "variant", "label": "Variant", "widget": "selectbox",
     "options": list(VARIANTS), "default": "GaussianNB",
     "help": "GaussianNB for continuous numeric attributes. CategoricalNB for categorical "
             "attributes encoded with Label encoding (codes 0, 1, 2, ...)."},
    {"name": "var_smoothing", "label": "Variance smoothing (GaussianNB)", "widget": "selectbox",
     "options": VAR_SMOOTHING, "default": "1e-9",
     "help": "Fraction of the largest feature variance added to every variance, so that a "
             "constant feature does not give a division by zero. Used by GaussianNB only."},
    {"name": "alpha", "label": "Laplace smoothing alpha (CategoricalNB)", "widget": "slider",
     "min": 0.0, "max": 2.0, "step": 0.1, "default": 1.0,
     "help": "Added to every category count: 1 = Laplace smoothing, 0 = raw frequencies "
             "(a category never seen with a class then gets a probability of almost 0). "
             "Used by CategoricalNB only."},
]


@dataclass
class NaiveBayesModel:
    """The fitted scikit-learn estimator plus what is needed to use it again."""
    estimator: Any
    variant: str
    features: list[str]
    classes: list[str]
    params: dict[str, Any]


def _check_params(params: dict[str, Any]) -> dict[str, Any]:
    variant = str(params.get("variant", "GaussianNB"))
    if variant not in VARIANTS:
        raise ValueError(f"Unknown Naive Bayes variant '{variant}'. "
                         f"Choose one of: {', '.join(VARIANTS)}.")
    if variant == "GaussianNB":
        try:
            var_smoothing = float(params.get("var_smoothing", 1e-9))
        except (TypeError, ValueError):
            raise ValueError("The variance smoothing must be a number.") from None
        if var_smoothing <= 0:
            raise ValueError("The variance smoothing must be greater than 0.")
        return {"variant": variant, "var_smoothing": var_smoothing}

    try:
        alpha = float(params.get("alpha", 1.0))
    except (TypeError, ValueError):
        raise ValueError("The smoothing alpha must be a number.") from None
    if alpha < 0:
        raise ValueError("The smoothing alpha cannot be negative.")
    return {"variant": variant, "alpha": alpha}


def _check_features(X: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Validate the feature matrix and return it as float64 (columns in training order)."""
    if X is None or not isinstance(X, pd.DataFrame) or X.empty or X.shape[1] == 0:
        raise ValueError("The feature set is empty. Import data and keep at least one feature.")

    if features is not None:
        missing = [f for f in features if f not in X.columns]
        if missing:
            raise ValueError(f"These features are missing for the prediction: {', '.join(missing)}.")
        X = X.reindex(columns=features)

    bad = [str(c) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if bad:
        raise ValueError(
            f"Naive Bayes needs numeric features, but these columns are not numeric: "
            f"{', '.join(bad)}. Encode them on the Preprocessing step.")

    nan_cols = [str(c) for c in X.columns if X[c].isna().any()]
    if nan_cols:
        raise ValueError(f"Missing values remain in: {', '.join(nan_cols)}. "
                         "Handle them on the Preprocessing step.")

    X = X.astype("float64")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("The features contain infinite values.")
    return X


def _check_codes(X: pd.DataFrame) -> np.ndarray:
    """CategoricalNB needs category codes 0, 1, 2, ... in every column."""
    values = X.to_numpy()
    bad = [str(c) for c, col in zip(X.columns, values.T)
           if (col < 0).any() or (col != np.round(col)).any()]
    if bad:
        raise ValueError(
            f"CategoricalNB needs category codes (whole numbers 0, 1, 2, ...), but these "
            f"columns contain negative or decimal values: {', '.join(bad)}. Use Label encoding "
            "on the Preprocessing step and do not scale these columns (no min-max, no z-score), "
            "or choose GaussianNB for continuous features.")
    return values.astype("int64")


def train(X_train: pd.DataFrame, y_train: pd.Series, params: dict[str, Any]) -> NaiveBayesModel:
    """Fit GaussianNB or CategoricalNB on the (already preprocessed) training set.

    params: {"variant": "GaussianNB" | "CategoricalNB", "var_smoothing": float, "alpha": float}
    """
    cfg = _check_params(params)
    X = _check_features(X_train)

    if y_train is None or len(y_train) == 0:
        raise ValueError("The training target is empty.")
    if len(y_train) != len(X):
        raise ValueError("The number of target labels does not match the number of rows.")
    if pd.Series(y_train).isna().any():
        raise ValueError("The target contains missing values. Handle them before training.")
    y = pd.Series(y_train).astype(str).to_numpy()

    if cfg["variant"] == "GaussianNB":
        estimator = GaussianNB(var_smoothing=cfg["var_smoothing"])
        estimator.fit(X.to_numpy(), y)
    else:
        # alpha = 0 would give log(0) for unseen (category, class) pairs.
        estimator = CategoricalNB(alpha=max(cfg["alpha"], 1e-10))
        estimator.fit(_check_codes(X), y)

    return NaiveBayesModel(estimator=estimator, variant=cfg["variant"],
                           features=[str(c) for c in X.columns],
                           classes=[str(c) for c in estimator.classes_], params=cfg)


def _categorical_log_scores(estimator: CategoricalNB, codes: np.ndarray) -> np.ndarray:
    """log P(C) + sum_i log P(x_i | C), for every row and class.

    Written by hand instead of calling estimator.predict_proba() because
    scikit-learn crashes (IndexError) on a code larger than any code seen in
    training. Such an unseen category gives no information about the class,
    so that feature is simply left out of the product for that row.
    """
    scores = np.tile(estimator.class_log_prior_, (len(codes), 1))
    for i, log_prob in enumerate(estimator.feature_log_prob_):
        col = codes[:, i]
        seen = col < log_prob.shape[1]
        scores[seen] += log_prob[:, col[seen]].T
    return scores


def predict_proba(model: NaiveBayesModel, X: pd.DataFrame) -> pd.DataFrame:
    """Class probabilities, shape (len(X), n_classes), columns = class labels, rows sum to 1."""
    X_checked = _check_features(X, model.features)

    if model.variant == "GaussianNB":
        proba = model.estimator.predict_proba(X_checked.to_numpy())
    else:
        scores = _categorical_log_scores(model.estimator, _check_codes(X_checked))
        scores -= scores.max(axis=1, keepdims=True)  # avoid exp() underflow
        proba = np.exp(scores)
        proba /= proba.sum(axis=1, keepdims=True)

    return pd.DataFrame(proba, columns=list(model.classes), index=X.index)


def predict(model: NaiveBayesModel, X: pd.DataFrame) -> list[str]:
    """The most probable class of every row of X."""
    proba = predict_proba(model, X).to_numpy()
    return [model.classes[i] for i in np.argmax(proba, axis=1)]
