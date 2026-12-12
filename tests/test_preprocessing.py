"""Functional tests of the preprocessing part (no pytest needed).

Run from the project root:    python tests/test_preprocessing.py
(pytest also works: every test_* function is a plain assert-based test.)

Each test builds a small dataset of one kind (numeric, categorical, missing
values, duplicates, constant columns, duplicated columns, numbers stored as
text, correlated columns, very low variance) and checks the result of the
function, that the input DataFrame is never modified, and that successive
operations can be chained.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules import explore  # noqa: E402
from modules import preprocessing as p  # noqa: E402

RNG = np.random.default_rng(42)


def expect_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError as exc:
        assert str(exc), "the error message must not be empty"
        return str(exc)
    raise AssertionError("a ValueError was expected")


def untouched(df, fn, *args, **kwargs):
    """Run fn on df and check df itself did not change."""
    before = df.copy(deep=True)
    result = fn(df, *args, **kwargs)
    assert df.equals(before), "the input DataFrame was modified"
    return result


# ---- datasets ------------------------------------------------------------
def numeric_df(n=100):
    return pd.DataFrame({"a": RNG.normal(10, 3, n), "b": RNG.integers(0, 50, n).astype(float),
                         "c": RNG.uniform(-5, 5, n)})


def categorical_df(n=60):
    return pd.DataFrame({"color": RNG.choice(["red", "green", "blue"], n),
                         "size": RNG.choice(["S", "M", "L", "XL"], n), "x": RNG.normal(size=n)})


def missing_df(n=80):
    df = pd.DataFrame({"num": RNG.normal(50, 10, n), "cat": RNG.choice(["u", "v", "u"], n),
                       "sparse": RNG.normal(size=n)})
    df.loc[RNG.choice(n, 8, replace=False), "num"] = np.nan
    df.loc[RNG.choice(n, 5, replace=False), "cat"] = None
    df.loc[RNG.choice(n, 60, replace=False), "sparse"] = np.nan          # 75% missing
    return df


# ---- missing values --------------------------------------------------------
def test_missing_mean_median_mode():
    df = missing_df()
    mean_out = untouched(df, p.missing_val, "Mean", ["num", "cat"])
    assert mean_out[["num", "cat"]].isna().sum().sum() == 0
    assert np.isclose(mean_out.loc[df["num"].isna(), "num"].iloc[0], df["num"].mean())
    # categorical column ALWAYS uses the most frequent value, even with "Mean"
    assert set(mean_out.loc[df["cat"].isna(), "cat"]) == {df["cat"].mode()[0]}
    med = p.missing_val(df, "Median", ["num"])
    assert np.isclose(med.loc[df["num"].isna(), "num"].iloc[0], df["num"].median())
    mode = p.missing_val(df, "Most frequent")
    assert mode.isna().sum().sum() == 0 and mode.shape == df.shape


def test_missing_drop_rows_and_columns():
    df = missing_df()
    rows = untouched(df, p.missing_val, "Drop rows", ["num"])
    assert len(rows) == len(df) - int(df["num"].isna().sum()) and rows.index.equals(pd.RangeIndex(len(rows)))
    cols = untouched(df, p.drop_col_missing, 50)
    assert "sparse" not in cols.columns and {"num", "cat"} <= set(cols.columns)
    expect_error(p.drop_col_missing, df, 90)                    # nothing above 90%
    expect_error(p.missing_val, numeric_df(), "Mean")           # nothing to fill


def test_missing_edge_cases():
    df = pd.DataFrame({"a": [np.nan] * 5, "b": [1.0, 2, 3, 4, 5]})
    assert "only missing" in expect_error(p.missing_val, df, "Mean")
    assert "nothing to do" in expect_error(p.missing_val, df, "Drop rows", ["b"])
    expect_error(p.missing_val, df, "Drop rows", ["a"])         # would empty the dataset


# ---- duplicates --------------------------------------------------------------
def test_remove_duplicates():
    base = numeric_df(30)
    df = pd.concat([base, base.iloc[:5], base.iloc[:2]], ignore_index=True)
    out = untouched(df, p.remove_dup, "first")
    assert len(out) == 30 and out.index.equals(pd.RangeIndex(30))
    last = p.remove_dup(df, "last")
    assert len(last) == 30
    expect_error(p.remove_dup, base)
    info = p.advice_dup(df)
    assert "7 duplicated" in info["message"] and len(info["table"]) == 12   # rows 0-1 x3, rows 2-4 x2


# ---- types stored as object --------------------------------------------------
def test_type_detection_object_columns():
    n = 40
    df = pd.DataFrame({
        "area": pd.Series([float(x) for x in RNG.normal(5000, 400, n)], dtype=object),
        "price": [str(x) for x in RNG.integers(100, 900, n)],
        "zip": [f"{x:05d}" for x in RNG.integers(1, 9999, n)],            # leading zeros: must stay text
        "city": RNG.choice(["a", "b", "c"], n),
        "ok": RNG.normal(size=n)})
    found = explore.detect_type_issues(df).set_index("Column")
    assert found.loc["area", "Proposed type"] == "float"
    assert found.loc["price", "Proposed type"] == "integer"
    assert "zip" not in found.index and "city" not in found.index and "ok" not in found.index
    changes = {c: explore._PROPOSAL_TYPES[t] for c, t in found["Proposed type"].items()}
    out = untouched(df, explore.apply_type_changes, changes)
    assert pd.api.types.is_numeric_dtype(out["area"]) and pd.api.types.is_numeric_dtype(out["price"])


def test_type_conversion_failures_are_clean():
    df = pd.DataFrame({"a": ["1.5", "2", "3"], "b": ["yes", "no", "yes"]})
    expect_error(explore.apply_type_changes, df, {"a": "integer"})        # decimals -> friendly error
    expect_error(explore.apply_type_changes, df, {"b": "boolean"})
    partial = pd.DataFrame({"v": [str(i) for i in range(39)] + ["n/a"]})
    row = explore.near_numeric_report(partial).iloc[0]
    assert row["Blocking values"] == 1


# ---- useless columns -----------------------------------------------------------
def test_column_suggestions():
    n = 200
    price = RNG.integers(100, 900, n).astype(float)
    df = pd.DataFrame({"id": range(1, n + 1), "price": price, "price_annuel": price * 12,
                       "twin": price, "country": "DZ", "noisy": price + RNG.normal(0, 15, n),
                       "almost": [0] * 199 + [1], "free": RNG.normal(size=n)})   # 99.5% zeros
    table = untouched(df, p.suggest_col_drop)
    reasons = table.groupby("Column")["Reason"].apply(list).to_dict()
    assert reasons["country"] == ["Constant column"]
    assert reasons["twin"] == ["Duplicated column"]
    assert reasons["price_annuel"] == ["Redundant column"]
    assert "Highly correlated" in reasons["noisy"]
    assert "Quasi-constant" in reasons["almost"]
    assert "Identifier" in reasons["id"]
    assert "free" not in reasons and "price" not in reasons               # the earlier column is kept
    out = untouched(df, p.drop_col, ["country", "twin"])
    assert "country" not in out.columns and out.shape == (n, 6)
    expect_error(p.drop_col, df, list(df.columns))
    expect_error(p.drop_col, df, [])


def test_low_variance_numeric():
    df = pd.DataFrame({"flat": 1000.0 + RNG.normal(0, 0.0001, 50), "real": RNG.normal(size=50)})
    assert "Very low variance" in set(p.suggest_col_drop(df)["Reason"])


# ---- scaling -------------------------------------------------------------------
def test_min_max():
    df = numeric_df()
    out = untouched(df, p.min_max_normalization, ["a", "b"], "0 to 1")
    for c in ("a", "b"):
        assert np.isclose(out[c].min(), 0) and np.isclose(out[c].max(), 1)
    assert out["c"].equals(df["c"])                                      # unselected column untouched
    neg = p.min_max_normalization(df, ["a"], "-1 to 1")
    assert np.isclose(neg["a"].min(), -1) and np.isclose(neg["a"].max(), 1)
    # missing values stay missing, constant column -> lower bound
    tricky = pd.DataFrame({"x": [1.0, np.nan, 3.0], "k": [7.0, 7.0, 7.0]})
    out = p.min_max_normalization(tricky, ["x", "k"])
    assert out["x"].isna().tolist() == [False, True, False] and (out["k"] == 0).all()
    expect_error(p.min_max_normalization, categorical_df(), ["color"])
    expect_error(p.min_max_normalization, df, [])


def test_zscore():
    df = numeric_df()
    out = untouched(df, p.z_score_standardization, ["a", "b", "c"])
    for c in ("a", "b", "c"):
        assert np.isclose(out[c].mean(), 0, atol=1e-9) and np.isclose(out[c].std(ddof=0), 1)
    tricky = pd.DataFrame({"x": [1.0, np.nan, 3.0, 5.0], "k": [2.0] * 4})
    out = p.z_score_standardization(tricky, ["x", "k"])
    assert out["x"].isna().tolist() == [False, True, False, False] and (out["k"] == 0).all()
    assert not np.isinf(out.to_numpy(dtype=float)[~np.isnan(out.to_numpy(dtype=float))]).any()


def test_scaling_warnings_detect_incompatible_steps():
    df = numeric_df()
    scaled = p.min_max_normalization(df, ["a"])
    assert any("already" in m for m in p.warn_minmax(scaled, ["a"]))
    assert any("stacking" in m for m in p.warn_zscore(scaled, ["a"]))
    dummies = pd.DataFrame({"d": RNG.integers(0, 2, 50)})
    assert any("two values" in m for m in p.warn_zscore(dummies, ["d"]))


# ---- discretization ------------------------------------------------------------
def test_discretization():
    df = numeric_df()
    width = untouched(df, p.discretization, ["a"], 4, "Equal width")
    assert width["a"].nunique() == 4 and width["a"].dtype == object
    freq = p.discretization(df, ["a"], 5, "Equal frequency")
    counts = freq["a"].value_counts()
    assert counts.max() - counts.min() <= 2                              # balanced intervals
    with_nan = df.copy(); with_nan.loc[0, "a"] = np.nan
    assert pd.isna(p.discretization(with_nan, ["a"], 3)["a"].iloc[0])
    expect_error(p.discretization, pd.DataFrame({"k": [1.0] * 10}), ["k"])
    expect_error(p.discretization, df, ["a"], 1)
    expect_error(p.discretization, categorical_df(), ["color"])


# ---- encoding ------------------------------------------------------------------
def test_label_encoding():
    df = categorical_df()
    out = untouched(df, p.cat_encoding, ["color", "size"], "Label encoding")
    assert pd.api.types.is_integer_dtype(out["color"]) and out["color"].max() == 2
    assert out.loc[df["color"] == "blue", "color"].unique().tolist() == [0]   # alphabetical, deterministic
    again = p.cat_encoding(df, ["color"], "Label encoding")
    assert again["color"].equals(out["color"])
    with_nan = df.copy(); with_nan.loc[0, "color"] = None
    assert p.cat_encoding(with_nan, ["color"])["color"].isna().sum() == 1


def test_one_hot_encoding():
    df = categorical_df()
    out = untouched(df, p.cat_encoding, ["color"], "One-hot encoding")
    assert out.columns.tolist() == ["color_blue", "color_green", "color_red", "size", "x"]   # same position
    assert (out[["color_blue", "color_green", "color_red"]].sum(axis=1) == 1).all()
    assert all(pd.api.types.is_integer_dtype(out[c]) for c in out.columns if c.startswith("color_"))
    clash = df.assign(color_red=1)
    expect_error(p.cat_encoding, clash, ["color"], "One-hot encoding")
    expect_error(p.cat_encoding, df, ["x"])                      # numeric column
    wide = pd.DataFrame({"k": [f"v{i}" for i in range(150)]})
    expect_error(p.cat_encoding, wide, ["k"], "One-hot encoding")


# ---- chaining and classification compatibility ----------------------------------
def test_chain_then_classify():
    n = 150
    df = pd.DataFrame({
        "id": range(n), "price": RNG.integers(100, 900, n).astype(float),
        "area": pd.Series([float(x) for x in RNG.normal(5000, 500, n)], dtype=object),
        "kind": RNG.choice(["flat", "house", "villa"], n), "city": "Alger",
        "label": RNG.choice(["yes", "no"], n)})
    df.loc[RNG.choice(n, 12, replace=False), "price"] = np.nan
    df = pd.concat([df, df.iloc[:6]], ignore_index=True)
    original = df.copy(deep=True)

    current = df
    current = explore.apply_type_changes(current, {"area": "numeric (coerce errors to NaN)"})
    current = p.remove_dup(current)
    current = p.drop_col(current, ["id", "city"])
    current = p.missing_val(current, "Median")
    current = p.cat_encoding(current, ["kind"], "One-hot encoding")
    current = p.z_score_standardization(current, ["price", "area"])
    assert df.equals(original), "the original dataset must stay intact"
    assert current.isna().sum().sum() == 0

    from modules import classifiers                                    # compatibility with the real KNN
    result = classifiers.train_model(
        "knn",
        current,
        "label",
        {"k": 5, "metric": "euclidean", "weights": "uniform"},
        0.2,
        [],
    )
    assert result["n_train"] + result["n_test"] == len(current)


def test_registry_is_consistent():
    ids = [op["id"] for op in p.PREPROCESSING_OPS]
    assert len(ids) == len(set(ids)) == 9
    for op in p.PREPROCESSING_OPS:
        assert callable(op["apply"]) and op["params"] is not None
        names = {s["name"] for s in op["params"]}
        import inspect
        accepted = set(inspect.signature(op["apply"]).parameters) - {"df"}
        assert names <= accepted, f"{op['id']}: widget names {names - accepted} not accepted by the function"
        if "warn" in op:
            assert names <= set(inspect.signature(op["warn"]).parameters), op["id"]


if __name__ == "__main__":
    import traceback
    failures = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    sys.exit(1 if failures else 0)
