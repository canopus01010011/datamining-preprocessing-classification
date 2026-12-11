"""C4.5-style decision tree using scikit-learn's entropy criterion.
/
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_graphviz

RANDOM_STATE = 42



#this is a list of parameters that will allow the user to choose the max depth he wants to apply to split the node and the max depth of the tree
PARAMS: list[dict[str, Any]] = [
    {
        "name": "min_samples_split",
        "label": "Minimum samples required to split a node",
        "widget": "slider",
        "min": 2,
        "max": 20,
        "step": 1,
        "default": 2,
        "help": "A node is split only when it contains at least this many training rows.",
    },
    {
        "name": "max_depth",
        "label": "Maximum tree depth",
        "widget": "slider",
        "min": 1,
        "max": 20,  # replaced dynamically by the Modeling page
        "step": 1,
        "default": 5,
        "help": "Limits how many levels the learned tree can have.",
    },
    {
        "name": "pruning",
        "label": "Post-pruning",
        "widget": "checkbox",
        "default": True,
        "help": "Selects a cost-complexity pruning level using a validation subset of the training data.",
    },
]

#this function verify if there's a list of features, none numeric or it has missing values if so it raises an error message 

def _prepare_features(X: pd.DataFrame, expected_features: list[str] | None = None) -> pd.DataFrame:
    """Validate and convert a feature matrix to numeric float values."""
    if X is None or not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("The feature dataset is empty. Import data and choose at least one feature.")

    frame = X.copy()
    if expected_features is not None:
        missing = [name for name in expected_features if name not in frame.columns]
        if missing:
            raise ValueError(
                f"The prediction data is missing feature(s): {', '.join(map(str, missing))}."
            )
        frame = frame.reindex(columns=expected_features)

    non_numeric = [
        str(column)
        for column in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise ValueError(
            "C4.5 (entropy version) needs numeric features. Encode these columns first: "
            + ", ".join(non_numeric)
            + ". Use Preprocessing → Categorical encoding."
        )

    missing_columns = [str(column) for column in frame.columns if frame[column].isna().any()]
    if missing_columns:
        raise ValueError(
            "Missing values remain in these feature columns: "
            + ", ".join(missing_columns)
            + ". Handle them on the Preprocessing step before training."
        )

    try:
        return frame.astype("float64")
    except (TypeError, ValueError) as exc:
        raise ValueError("All C4.5 features must contain valid numeric values.") from exc


#this function perpare the selected training set with the user selected params, if there's a problem it raises error messages 

def _prepare_target(y: pd.Series, expected_rows: int) -> pd.Series:
    """Validate the class labels and normalize them to strings."""
    if y is None:
        raise ValueError("The target column is missing.")

    target = pd.Series(y).reset_index(drop=True)
    if len(target) != expected_rows:
        raise ValueError("The number of target labels does not match the feature rows.")
    if target.empty:
        raise ValueError("The training target is empty.")
    if target.isna().any():
        raise ValueError("The target contains missing values. Handle them before training.")

    target = target.astype(str)
    if target.nunique() < 2:
        raise ValueError("C4.5 needs at least two different classes in the training set.")
    return target




def _integer_param(params: dict[str, Any], name: str, default: int, minimum: int) -> int:
    try:
        value = int(params.get(name, default))
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be an integer.") from None
    if value < minimum:
        raise ValueError(f"'{name}' must be at least {minimum}.")
    return value



#this function is important because the c45 sickit learn has and the one we studied in the TP aren't the same (i used the prof's one)
#here it's up to the user to choose the max depth
def _choose_pruning_alpha(
    X: pd.DataFrame,
    y: pd.Series,
    max_depth: int,
    min_samples_split: int,
) -> float:
    """Choose a cost-complexity pruning alpha using training-only validation.

    This is scikit-learn's cost-complexity pruning, not Quinlan's original
    C4.5 error-based pruning.  The final held-out test set is never used here.
    """
    counts = y.value_counts()
    if len(X) < 10 or counts.empty or int(counts.min()) < 2:
        return 0.0

    validation_size = max(len(counts), int(np.ceil(len(X) * 0.2)))
    validation_size = min(validation_size, len(X) - len(counts))
    if validation_size < 1:
        return 0.0

    stratify = y if int(counts.min()) >= 2 else None
    try:
        X_inner, X_valid, y_inner, y_valid = train_test_split(
            X,
            y,
            test_size=validation_size,
            random_state=RANDOM_STATE,
            stratify=stratify,
        )
    except ValueError:
        return 0.0

    base = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=RANDOM_STATE,
    )
    base.fit(X_inner, y_inner)
    candidates = np.unique(base.cost_complexity_pruning_path(X_inner, y_inner).ccp_alphas)
    if len(candidates) > 40:
        indices = np.linspace(0, len(candidates) - 1, 40, dtype=int)
        candidates = candidates[indices]

    best_alpha = 0.0
    best_accuracy = -1.0
    for alpha in candidates:
        candidate = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            ccp_alpha=float(alpha),
            random_state=RANDOM_STATE,
        )
        candidate.fit(X_inner, y_inner)
        score = float(accuracy_score(y_valid, candidate.predict(X_valid)))
        # In a tie, prefer the larger alpha because it produces the smaller tree.
        if score > best_accuracy + 1e-12 or (
            abs(score - best_accuracy) <= 1e-12 and float(alpha) > best_alpha
        ):
            best_accuracy = score
            best_alpha = float(alpha)

    return best_alpha


def train(X_train: pd.DataFrame, y_train: pd.Series, params: dict[str, Any]) -> DecisionTreeClassifier:
    """Fit an entropy-based decision tree.

    Parameters
    ----------
    X_train:
        Training features only.  Categorical columns must already be encoded.
    y_train:
        Training class labels.
    params:
        ``{"max_depth": int, "min_samples_split": int}``.

    Returns
    -------
    DecisionTreeClassifier
        The fitted estimator.  The dispatcher stores it and later passes it
        unchanged to predict(), predict_proba() and export_tree().
    """
    params = params or {}
    X = _prepare_features(X_train)
    y = _prepare_target(y_train, len(X))

    max_depth = _integer_param(params, "max_depth", default=5, minimum=1)
    min_samples_split = _integer_param(params, "min_samples_split", default=2, minimum=2)
    pruning = bool(params.get("pruning", True))
    ccp_alpha = (
        _choose_pruning_alpha(X, y, max_depth, min_samples_split)
        if pruning else 0.0
    )

    model = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        ccp_alpha=ccp_alpha,
        random_state=RANDOM_STATE,
    )
    model.fit(X, y)
    return model


def max_possible_depth(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    min_samples_split: int = 2,
) -> int:
    """Return the depth of an unrestricted tree on the supplied training data.

    This is the data-dependent upper bound used by the Streamlit depth slider.
    The preview receives the same preprocessed training subset that is later
    used for model training, never the held-out test rows.
    """
    X = _prepare_features(X_train)
    y = _prepare_target(y_train, len(X))
    min_samples_split = _integer_param(
        {"min_samples_split": min_samples_split},
        "min_samples_split",
        default=2,
        minimum=2,
    )

    full_tree = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=None,
        min_samples_split=min_samples_split,
        random_state=RANDOM_STATE,
    )
    full_tree.fit(X, y)
    return int(full_tree.get_depth())


def _aligned_features(model: DecisionTreeClassifier, X: pd.DataFrame) -> pd.DataFrame:
    expected = [str(name) for name in getattr(model, "feature_names_in_", [])]
    frame = _prepare_features(X, expected if expected else None)
    if expected and list(map(str, frame.columns)) != expected:
        frame.columns = [str(column) for column in frame.columns]
        frame = frame.reindex(columns=expected)
    return frame


def predict(model: DecisionTreeClassifier, X: pd.DataFrame) -> list[str]:
    """Predict one class label for each row in ``X``."""
    if model is None or not hasattr(model, "predict"):
        raise ValueError("The C4.5 model has not been trained.")
    aligned = _aligned_features(model, X)
    return [str(value) for value in model.predict(aligned)]


def predict_proba(model: DecisionTreeClassifier, X: pd.DataFrame) -> pd.DataFrame:
    """Return class probabilities, with one column per learned class."""
    if model is None or not hasattr(model, "predict_proba"):
        raise ValueError("The C4.5 model has not been trained.")
    aligned = _aligned_features(model, X)
    probabilities = model.predict_proba(aligned)
    classes = [str(value) for value in model.classes_]
    return pd.DataFrame(probabilities, columns=classes, index=aligned.index)


def export_tree(
    model: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
) -> str:
    """Export the fitted tree as Graphviz DOT for st.graphviz_chart()."""
    if model is None or not hasattr(model, "tree_"):
        raise ValueError("The C4.5 tree has not been trained yet.")

    features = [str(name) for name in feature_names] if feature_names else None
    classes = [str(name) for name in class_names] if class_names else [
        str(value) for value in model.classes_
    ]
    return export_graphviz(
        model,
        out_file=None,
        feature_names=features,
        class_names=classes,
        filled=True,
        rounded=True,
        special_characters=True,
        proportion=False,
        precision=3,
    )


