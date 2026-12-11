"""Tests of the own CART implementation (no pytest needed).

Run from the project root:    python tests/test_cart.py
(pytest also works.)

The reference is sklearn.tree.DecisionTreeClassifier, which is also a CART:
with the same hyperparameters, both trees must reach the same accuracy on
the same split (the exact tree can differ only when two splits are tied).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules import classifiers  # noqa: E402
from modules.algos import cart  # noqa: E402

PARAMS = {"criterion": "gini", "max_depth": 4, "min_samples_split": 2, "min_samples_leaf": 1}


def _split(loader):
    data = loader(as_frame=True)
    X, y = data.data, data.target.map(lambda i: data.target_names[i]).astype(str)
    return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


def expect_error(fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        assert str(exc)
        return str(exc)
    raise AssertionError("a ValueError was expected")


def test_impurity_values():
    # pure node -> 0 ; 50/50 -> 0.5 (gini) and 1 bit (entropy) ; 3 equal classes -> 2/3
    assert np.isclose(cart.gini(np.array([10, 0]))[0], 0.0)
    assert np.isclose(cart.gini(np.array([5, 5]))[0], 0.5)
    assert np.isclose(cart.entropy(np.array([5, 5]))[0], 1.0)
    assert np.isclose(cart.gini(np.array([4, 4, 4]))[0], 2 / 3)


def test_simple_threshold():
    # One feature, class changes between 3 and 10: the midpoint 6.5 must be chosen.
    X = pd.DataFrame({"x": [1, 2, 3, 10, 11, 12]})
    y = pd.Series(["a", "a", "a", "b", "b", "b"])
    model = cart.train(X, y, PARAMS)
    assert model.root.threshold == 6.5
    assert model.n_leaves == 2 and model.depth == 1
    assert cart.predict(model, pd.DataFrame({"x": [0, 6, 7, 50]})) == ["a", "a", "b", "b"]


def test_same_tree_as_sklearn():
    """Same size, same depth and same training accuracy as sklearn's CART.

    When two splits have EXACTLY the same impurity, sklearn picks one at
    random (it shuffles the features with random_state) while this file
    keeps the first one. So the test accuracy is compared with the range
    sklearn reaches over 10 random_state values, not with one value.
    """
    for loader in (load_iris, load_wine, load_breast_cancer):
        X_tr, X_te, y_tr, y_te = _split(loader)
        for criterion in ("gini", "entropy"):
            for depth in (2, 4, 8):
                params = {**PARAMS, "criterion": criterion, "max_depth": depth}
                ours = cart.train(X_tr, y_tr, params)
                train_ours = np.mean(np.array(cart.predict(ours, X_tr)) == y_tr.to_numpy())
                test_ours = np.mean(np.array(cart.predict(ours, X_te)) == y_te.to_numpy())
                refs = [DecisionTreeClassifier(criterion=criterion, max_depth=depth,
                                               random_state=rs).fit(X_tr, y_tr) for rs in range(10)]
                tag = (loader.__name__, criterion, depth)
                assert np.isclose(train_ours, refs[0].score(X_tr, y_tr)), tag
                assert ours.n_leaves in {r.get_n_leaves() for r in refs}, tag
                assert ours.depth == refs[0].get_depth(), tag
                scores = [r.score(X_te, y_te) for r in refs]
                assert min(scores) - 0.03 <= test_ours <= max(scores) + 0.03, (tag, test_ours, scores)
    # with no depth limit, a tree learns the training set perfectly (no duplicate rows)
    X_tr, X_te, y_tr, y_te = _split(load_iris)
    full = cart.train(X_tr, y_tr, {**PARAMS, "max_depth": 20})
    assert np.mean(np.array(cart.predict(full, X_tr)) == y_tr.to_numpy()) == 1.0


def test_probabilities_and_stopping_rules():
    X_tr, X_te, y_tr, _ = _split(load_iris)
    model = cart.train(X_tr, y_tr, {**PARAMS, "min_samples_leaf": 10})
    proba = cart.predict_proba(model, X_te)
    assert list(proba.columns) == model.classes
    assert np.allclose(proba.sum(axis=1), 1.0)

    def leaves(node):
        return [node] if node.is_leaf else leaves(node.left) + leaves(node.right)
    assert all(leaf.n_samples >= 10 for leaf in leaves(model.root))
    assert model.depth <= PARAMS["max_depth"]
    assert np.isclose(sum(model.feature_importances.values()), 1.0)


def test_export_and_path():
    X_tr, X_te, y_tr, _ = _split(load_iris)
    model = cart.train(X_tr, y_tr, PARAMS)
    dot = cart.export_tree(model, model.features, model.classes)
    assert dot.startswith("digraph") and dot.rstrip().endswith("}")
    assert dot.count("->") == model.n_nodes - 1          # a tree has n - 1 edges
    path = cart.decision_path(model, X_te.iloc[0].to_dict())
    assert path[-1].startswith("Leaf")


def test_friendly_errors():
    X = pd.DataFrame({"color": ["red", "blue", "red", "blue"]})
    y = pd.Series(["a", "b", "a", "b"])
    assert "numeric" in expect_error(cart.train, X, y, PARAMS)
    X2 = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0]})
    assert "Missing" in expect_error(cart.train, X2, y, PARAMS)
    assert "single class" in expect_error(cart.train, pd.DataFrame({"x": [1, 2]}),
                                          pd.Series(["a", "a"]), PARAMS)
    expect_error(cart.train, pd.DataFrame({"x": [1, 2]}), pd.Series(["a", "b"]),
                 {**PARAMS, "criterion": "chi2"})


def test_through_the_dispatcher():
    data = load_iris(as_frame=True)
    df = data.frame.rename(columns={"target": "species"})
    df["species"] = df["species"].map(lambda i: data.target_names[i])
    res = classifiers.train_model("cart", df, "species", PARAMS, 0.2, [])
    assert res["tree_dot"].startswith("digraph")
    assert len(res["y_pred"]) == res["n_test"] == 30
    out = classifiers.predict_one(res["model"], df.drop(columns="species").iloc[0].to_dict())
    assert out["label"] == "setosa" and out["path"]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(tests)} tests passed")
