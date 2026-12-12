"""Tests of modules/algos/naive_bayes.py (no pytest needed).

Run from the project root:    python tests/test_naive_bayes.py
(pytest also works.)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB, GaussianNB

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules import classifiers, pipeline  # noqa: E402
from modules.algos import naive_bayes as nb  # noqa: E402

RNG = np.random.default_rng(0)


def expect_error(fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        assert str(exc)
        return str(exc)
    raise AssertionError("a ValueError was expected")


def numeric_data(n=120):
    X = pd.DataFrame({"a": RNG.normal(0, 1, n), "b": RNG.normal(5, 2, n)})
    y = pd.Series(np.where(X["a"] + 0.3 * X["b"] > 1.5, "yes", "no"))
    return X, y


def categorical_data(n=150):
    X = pd.DataFrame({"color": RNG.integers(0, 3, n), "size": RNG.integers(0, 4, n)})
    y = pd.Series(np.where((X["color"] == 2) | (X["size"] == 0), "A", "B"))
    return X, y


def check_proba(proba, n, classes):
    assert proba.shape == (n, len(classes))
    assert list(proba.columns) == classes
    assert all(isinstance(c, str) for c in proba.columns)
    assert np.allclose(proba.sum(axis=1), 1.0)


# ---- the two variants match scikit-learn ------------------------------------
def test_gaussian():
    X, y = numeric_data()
    model = nb.train(X, y, {"variant": "GaussianNB", "var_smoothing": "1e-9"})
    proba = nb.predict_proba(model, X)
    check_proba(proba, len(X), ["no", "yes"])
    ref = GaussianNB().fit(X.to_numpy(), y)
    assert np.allclose(proba.to_numpy(), ref.predict_proba(X.to_numpy()))
    pred = nb.predict(model, X)
    assert pred == list(ref.predict(X.to_numpy()))
    assert all(isinstance(p, str) for p in pred)
    assert model.params == {"variant": "GaussianNB", "var_smoothing": 1e-9}


def test_categorical():
    X, y = categorical_data()
    for alpha in (0.0, 0.5, 1.0):
        model = nb.train(X, y, {"variant": "CategoricalNB", "alpha": alpha})
        proba = nb.predict_proba(model, X)
        check_proba(proba, len(X), ["A", "B"])
        ref = CategoricalNB(alpha=max(alpha, 1e-10)).fit(X.to_numpy(), y)
        assert np.allclose(proba.to_numpy(), ref.predict_proba(X.to_numpy()))
        assert nb.predict(model, X) == list(ref.predict(X.to_numpy()))


def test_categorical_accepts_whole_floats():
    # e.g. a label-encoded column that became float64 after mode imputation
    X, y = categorical_data()
    model = nb.train(X.astype("float64"), y, {"variant": "CategoricalNB", "alpha": 1.0})
    assert len(nb.predict(model, X)) == len(X)


# ---- edge cases -------------------------------------------------------------
def test_unseen_category_code():
    X, y = categorical_data()
    model = nb.train(X, y, {"variant": "CategoricalNB", "alpha": 1.0})
    new = pd.DataFrame({"color": [7, 2], "size": [1, 9]})  # 7 and 9 never seen
    proba = nb.predict_proba(model, new)
    check_proba(proba, 2, ["A", "B"])
    # row 0: only "size" = 1 counts -> same as a model trained on "size" alone
    only_size = nb.train(X[["size"]], y, {"variant": "CategoricalNB", "alpha": 1.0})
    assert np.allclose(proba.iloc[0], nb.predict_proba(only_size, new[["size"]].iloc[[0]]).iloc[0])


def test_categorical_rejects_scaled_values():
    X, y = categorical_data()
    msg = expect_error(nb.train, X / 3.0, y, {"variant": "CategoricalNB"})
    assert "Label encoding" in msg
    expect_error(nb.train, X - 1, y, {"variant": "CategoricalNB"})
    model = nb.train(X, y, {"variant": "CategoricalNB"})
    expect_error(nb.predict, model, pd.DataFrame({"color": [0.5], "size": [1]}))
    expect_error(nb.predict_proba, model, pd.DataFrame({"color": [-1], "size": [1]}))


def test_bad_inputs():
    X, y = numeric_data()
    expect_error(nb.train, X.iloc[:0], y.iloc[:0], {})
    expect_error(nb.train, X, y, {"variant": "Multinomial"})
    expect_error(nb.train, X, y, {"variant": "GaussianNB", "var_smoothing": 0})
    expect_error(nb.train, X, y, {"variant": "CategoricalNB", "alpha": -1})
    expect_error(nb.train, X, y.iloc[:10], {})
    with_text = X.assign(c=["x"] * len(X))
    assert "Encode" in expect_error(nb.train, with_text, y, {})
    with_nan = X.copy()
    with_nan.iloc[0, 0] = np.nan
    expect_error(nb.train, with_nan, y, {})

    model = nb.train(X, y, {})
    expect_error(nb.predict, model, X.iloc[:0])
    assert "b" in expect_error(nb.predict, model, X[["a"]])
    # extra / reordered columns are fine: aligned on the training features
    shuffled = X[["b", "a"]].assign(extra=1.0)
    assert nb.predict(model, shuffled) == nb.predict(model, X)


def test_single_class():
    X, _ = numeric_data(20)
    y = pd.Series(["only"] * len(X))
    for variant in nb.VARIANTS:
        Xv = X.abs().round() if variant == "CategoricalNB" else X
        model = nb.train(Xv, y, {"variant": variant})
        check_proba(nb.predict_proba(model, Xv), len(Xv), ["only"])
        assert set(nb.predict(model, Xv)) == {"only"}


def test_multiclass():
    X, _ = categorical_data()
    y = pd.Series([f"c{v}" for v in X["color"]])
    model = nb.train(X, y, {"variant": "CategoricalNB"})
    check_proba(nb.predict_proba(model, X), len(X), ["c0", "c1", "c2"])


# ---- integration with the shared pipeline (classifiers.py is not modified) ---
def raw_dataset(n=200):
    df = pd.DataFrame({
        "outlook": RNG.choice(["sunny", "rain", "overcast"], n),
        "windy": RNG.choice(["yes", "no"], n),
        "temp": RNG.normal(20, 6, n).round(1),
    })
    df["play"] = np.where((df["outlook"] == "overcast") | (df["windy"] == "no"), "yes", "no")
    return df


def test_pipeline_categorical():
    df = raw_dataset().drop(columns="temp")
    recipe = [{"op_id": "encoding",
               "params": {"method": "Label encoding", "columns": ["outlook", "windy"]}}]
    fitted = pipeline.fit_pipeline(df, "play", recipe, 0.3)
    out = classifiers._train_tree_like(nb, fitted["X_train"], fitted["X_test"],
                                       fitted["y_train"], fitted["y_test"],
                                       {"variant": "CategoricalNB", "alpha": 1.0})
    assert len(out["y_pred"]) == len(out["y_test"]) == out["n_test"]
    assert np.allclose(np.sum(out["y_proba"], axis=1), 1.0)
    assert out["params"] == {"variant": "CategoricalNB", "alpha": 1.0}
    assert np.mean(np.array(out["y_pred"]) == np.array(out["y_test"])) > 0.9

    # the Prediction page path: replay the fitted encoders on one raw row
    row = pipeline.transform_instance(fitted, {"outlook": "overcast", "windy": "yes"})
    X = pd.DataFrame([row], columns=out["features"])
    assert nb.predict(out["model"], X) == ["yes"]
    assert np.isclose(nb.predict_proba(out["model"], X).iloc[0].sum(), 1.0)


def test_pipeline_gaussian_with_zscore():
    df = raw_dataset()
    recipe = [{"op_id": "encoding",
               "params": {"method": "Label encoding", "columns": ["outlook", "windy"]}},
              {"op_id": "zscore", "params": {"columns": ["temp"]}}]
    fitted = pipeline.fit_pipeline(df, "play", recipe, 0.3)
    out = classifiers._train_tree_like(nb, fitted["X_train"], fitted["X_test"],
                                       fitted["y_train"], fitted["y_test"],
                                       {"variant": "GaussianNB", "var_smoothing": "1e-9"})
    assert set(out["classes"]) == {"yes", "no"}
    row = pipeline.transform_instance(fitted, {"outlook": "rain", "windy": "no", "temp": 25.0})
    X = pd.DataFrame([row], columns=out["features"])
    assert nb.predict(out["model"], X)[0] in out["classes"]

    # the scaled temp column is refused by CategoricalNB with a clear message
    msg = expect_error(classifiers._train_tree_like, nb, fitted["X_train"], fitted["X_test"],
                       fitted["y_train"], fitted["y_test"], {"variant": "CategoricalNB"})
    assert "temp" in msg


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
