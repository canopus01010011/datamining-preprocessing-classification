"""Tests of the evaluation, prediction and history parts (no pytest needed).

Run from the project root:    python tests/test_evaluation_prediction.py
(pytest also works.)

compute_metrics() is computed by hand from the confusion matrix; here every
value is compared with sklearn.metrics on random predictions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules import classifiers, history  # noqa: E402
from modules import evaluation as ev  # noqa: E402
from modules import prediction as pr  # noqa: E402

RNG = np.random.default_rng(0)


def expect_error(fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        assert str(exc)
        return str(exc)
    raise AssertionError("a ValueError was expected")


# ---- evaluation -------------------------------------------------------------
def test_matches_sklearn():
    for k in (2, 3, 5):
        labels = [f"c{i}" for i in range(k)]
        for _ in range(30):
            y_true = RNG.choice(labels, 80).tolist()
            # 60 % correct, the rest random -> realistic errors in every cell
            y_pred = [t if RNG.random() < 0.6 else str(RNG.choice(labels)) for t in y_true]
            m = ev.compute_metrics(y_true, y_pred, labels)
            assert np.isclose(m["accuracy"], skm.accuracy_score(y_true, y_pred))
            for key in ("precision", "recall", "f1"):
                fn = {"precision": skm.precision_score, "recall": skm.recall_score,
                      "f1": skm.f1_score}[key]
                assert np.isclose(m[key], fn(y_true, y_pred, average="macro", zero_division=0))
            assert m["confusion_matrix"] == skm.confusion_matrix(y_true, y_pred, labels=labels).tolist()
            w = ev.weighted_scores(m)
            assert np.isclose(w["f1_w"], skm.f1_score(y_true, y_pred, average="weighted",
                                                      zero_division=0))


def test_contract_shape():
    m = ev.compute_metrics(["a", "b", "b", "c"], ["a", "b", "c", "c"], ["a", "b", "c"])
    assert set(m) == {"accuracy", "precision", "recall", "f1", "labels", "confusion_matrix", "report"}
    assert list(m["report"].columns) == ["Precision", "Recall", "F1-score", "Support"]
    assert list(m["report"].index) == ["a", "b", "c"]
    assert m["report"]["Support"].dtype.kind == "i"
    assert m["confusion_matrix"] == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
    assert m["accuracy"] == 0.75


def test_never_predicted_class_gives_zero_not_nan():
    m = ev.compute_metrics(["a", "a", "b", "b"], ["a", "a", "a", "a"], ["a", "b"])
    assert m["report"].loc["b", "Precision"] == 0.0 and not np.isnan(m["precision"])


def test_evaluation_errors():
    expect_error(ev.compute_metrics, [], [], ["a"])
    expect_error(ev.compute_metrics, ["a", "b"], ["a"], ["a", "b"])


def test_unknown_test_class_is_appended():
    m = ev.compute_metrics(["a", "b", "z"], ["a", "b", "a"], ["a", "b"])
    assert m["labels"] == ["a", "b", "z"] and len(m["confusion_matrix"]) == 3


# ---- prediction ---------------------------------------------------------------
def _weather():
    return pd.DataFrame({
        "outlook": ["sunny", "rain", "overcast", "sunny", "rain", "overcast"] * 10,
        "temp": RNG.normal(22, 5, 60).round(1),
        "humidity": RNG.integers(30, 100, 60),
        "play": ["no", "yes", "yes", "no", "yes", "yes"] * 10,
    })


def test_input_schema():
    df = _weather()
    schema = pr.input_schema(df, ["outlook", "temp", "humidity"])
    by = {f["name"]: f for f in schema}
    assert [f["name"] for f in schema] == ["outlook", "temp", "humidity"]
    assert by["outlook"]["kind"] == "categorical"
    assert by["outlook"]["options"] == ["overcast", "rain", "sunny"]
    assert by["humidity"]["integer"] and by["humidity"]["step"] == 1
    assert by["temp"]["min"] <= by["temp"]["default"] <= by["temp"]["max"]
    assert not by["temp"]["integer"]
    expect_error(pr.input_schema, df, ["nope"])
    notes = pr.out_of_range(schema, {"temp": 500, "humidity": 50, "outlook": "rain"})
    assert len(notes) == 1 and "temp" in notes[0]


def test_predict_instance_replays_the_pipeline():
    """Label-encode 'outlook' and min-max scale the numbers, train CART, then
    predict from RAW values: the pipeline must encode / scale them again."""
    df = _weather()
    recipe = [
        {"op_id": "encoding", "label": "Encoding",
         "params": {"method": "Label encoding", "columns": ["outlook"]}},
        {"op_id": "minmax", "label": "Min-max",
         "params": {"columns": ["temp", "humidity"], "feature_range": "0 to 1"}},
    ]
    params = {"criterion": "gini", "max_depth": 3, "min_samples_split": 2, "min_samples_leaf": 1}
    res = classifiers.train_model("cart", df, "play", params, 0.25, recipe)
    out = pr.predict_instance(res, {"outlook": "sunny", "temp": 25.0, "humidity": 70})
    assert out["label"] == "no"               # sunny -> no, by construction of the data
    assert np.isclose(sum(out["probabilities"].values()), 1.0)
    assert out["confidence"] == out["probabilities"][out["label"]]
    assert list(out["probabilities"].values()) == sorted(out["probabilities"].values(), reverse=True)
    expect_error(pr.predict_instance, res, {"outlook": "sunny", "temp": 25.0})
    expect_error(pr.predict_instance, res, {"outlook": "snow", "temp": 25.0, "humidity": 70})


def test_c45_dispatch_and_prediction():
    df = pd.DataFrame({
        "measurement": [-2.0, -1.0, 1.0, 2.0] * 20,
        "signal": [-1.5, -0.5, 0.5, 1.5] * 20,
        "class": ["low", "low", "high", "high"] * 20,
    })
    params = {
        "max_depth": 3,
        "min_samples_split": 2,
        "pruning": False,
    }

    res = classifiers.train_model("c45", df, "class", params, 0.25, [])
    out = pr.predict_instance(res, {"measurement": -2.0, "signal": -1.5})

    assert any(model["id"] == "c45" for model in classifiers.MODELS)
    assert res["tree_dot"] and "digraph" in res["tree_dot"]
    assert out["label"] == "low"
    assert np.isclose(sum(out["probabilities"].values()), 1.0)
    assert out["confidence"] == out["probabilities"][out["label"]]


# ---- history --------------------------------------------------------------------
def test_history_records(tmp_path=None):
    import tempfile
    m = ev.compute_metrics(["a", "b"], ["a", "b"], ["a", "b"])
    result = {"params": {"k": 3}, "n_train": 8, "n_test": 2, "train_time_s": 0.01,
              "trained_at": "10:00:00"}
    run = history.make_run_record(1, "KNN", result, m, "iris.csv", "species",
                                  [{"label": "Min-max normalization"}])
    assert list(run) == history.RUN_COLUMNS
    assert run["Parameters"] == "k=3" and run["F1-score"] == 1.0
    assert run["Preprocessing"] == "Min-max normalization"

    pred = history.make_prediction_record(1, "CART", {"x": np.float64(1.5)},
                                          {"label": "a", "confidence": 0.9,
                                           "probabilities": {"a": 0.9, "b": 0.1}}, "iris.csv")
    assert list(pred) == history.PREDICTION_COLUMNS and '"x": 1.5' in pred["Input"]

    runs = history.to_frame([run, {**run, "Run": 2, "F1-score": 0.5}], history.RUN_COLUMNS)
    assert history.best_run_per_model(runs)["Run"].tolist() == [1]

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "sub" / "runs.csv"
        assert history.append_csv(path, run, history.RUN_COLUMNS)
        assert history.append_csv(path, run, history.RUN_COLUMNS)
        assert len(pd.read_csv(path)) == 2          # header written once


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"\n{len(tests)} tests passed")
