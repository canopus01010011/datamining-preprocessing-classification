"""
modules/history.py - run history ("historique") of trainings and predictions.

Owner: Evaluation / prediction teammate (Amira Senouci).
Called by: views/evaluation.py (training runs) and views/prediction.py
(predictions).

Why a history?
--------------
st.session_state.trained_models only keeps the LAST model of each algorithm:
retraining KNN with k = 7 overwrites the k = 3 result, and changing the data
clears every model. To compare experiments (k = 3 vs k = 7, gini vs entropy,
with or without normalization) we need to keep a trace of every run. Each
time a model is trained, one row is recorded with its settings and scores;
each time a prediction is made, one row is recorded with the input and the
answer.

Where it is stored
------------------
1. In the session, under two keys this module owns (the views never touch
   them directly, they call the functions below):
       run_history         list[dict]   one dict per training run, oldest first
       prediction_history  list[dict]   one dict per prediction, oldest first
2. On disk, appended to history/training_runs.csv and history/predictions.csv
   at the project root, so the trace survives a restart of the app. Writing
   to disk is best-effort: a read-only folder (some cloud hosts) only
   disables this part, the session history keeps working.

The functions that build the records are pure (no Streamlit), so they are
tested in tests/test_evaluation_prediction.py.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

HISTORY_DIR = Path(__file__).resolve().parent.parent / "history"
RUNS_FILE = HISTORY_DIR / "training_runs.csv"
PREDICTIONS_FILE = HISTORY_DIR / "predictions.csv"

RUN_KEY = "run_history"
PREDICTION_KEY = "prediction_history"

RUN_COLUMNS = ["Run", "Date", "Time", "Dataset", "Target", "Model", "Parameters",
               "Preprocessing", "Train rows", "Test rows", "Accuracy", "Precision",
               "Recall", "F1-score", "Weighted F1", "Train time (s)"]
PREDICTION_COLUMNS = ["#", "Date", "Time", "Dataset", "Model", "Predicted class",
                      "Confidence", "Probabilities", "Input"]


# ===========================================================================
# Pure functions (no Streamlit)
# ===========================================================================
def format_params(params: dict[str, Any] | None) -> str:
    """{'k': 5, 'metric': 'euclidean'} -> 'k=5, metric=euclidean'."""
    if not params:
        return "-"
    return ", ".join(f"{k}={v}" for k, v in params.items())


def format_preprocessing(operations: list[dict[str, Any]] | None) -> str:
    """Names of the preprocessing operations applied, in order."""
    names = [str(op.get("label") or op.get("op_id") or "?") for op in (operations or [])]
    return " → ".join(names) if names else "none"


TOKEN = "_history_run_id"


def is_recorded(train_result: dict[str, Any]) -> bool:
    """True once this training result has been written to the history.

    Each recorded result is stamped with a unique id. A retrain creates a NEW
    result dict without the stamp, so it is recorded as a new run, even if it
    happens in the same second with the same settings.
    """
    return TOKEN in train_result


def make_run_record(number: int, model_name: str, train_result: dict[str, Any],
                    metrics: dict[str, Any], dataset: str, target: str,
                    operations: list[dict[str, Any]] | None) -> dict[str, Any]:
    """One row of the training history."""
    from modules.evaluation import weighted_scores
    now = datetime.now()
    return {
        "Run": number,
        "Date": now.strftime("%Y-%m-%d"),
        "Time": train_result.get("trained_at") or now.strftime("%H:%M:%S"),
        "Dataset": dataset,
        "Target": target,
        "Model": model_name,
        "Parameters": format_params(train_result.get("params")),
        "Preprocessing": format_preprocessing(operations),
        "Train rows": int(train_result.get("n_train", 0)),
        "Test rows": int(train_result.get("n_test", 0)),
        "Accuracy": round(float(metrics["accuracy"]), 4),
        "Precision": round(float(metrics["precision"]), 4),
        "Recall": round(float(metrics["recall"]), 4),
        "F1-score": round(float(metrics["f1"]), 4),
        "Weighted F1": round(weighted_scores(metrics)["f1_w"], 4),
        "Train time (s)": float(train_result.get("train_time_s", 0.0)),
    }


def make_prediction_record(number: int, model_name: str, input_row: dict[str, Any],
                           result: dict[str, Any], dataset: str) -> dict[str, Any]:
    """One row of the prediction history."""
    now = datetime.now()
    probs = result.get("probabilities") or {}
    return {
        "#": number,
        "Date": now.strftime("%Y-%m-%d"),
        "Time": now.strftime("%H:%M:%S"),
        "Dataset": dataset,
        "Model": model_name,
        "Predicted class": str(result["label"]),
        "Confidence": round(float(result.get("confidence", 0.0)), 4),
        "Probabilities": ", ".join(f"{c}: {p:.1%}" for c, p in probs.items()),
        "Input": json.dumps({k: _plain(v) for k, v in input_row.items()}, ensure_ascii=False),
    }


def to_frame(records: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    """History list -> DataFrame with a fixed column order (empty-safe)."""
    return pd.DataFrame(records, columns=columns)


def best_run_per_model(runs: pd.DataFrame) -> pd.DataFrame:
    """For each model, the run with the highest F1-score (then accuracy)."""
    if runs.empty:
        return runs
    ordered = runs.sort_values(["F1-score", "Accuracy", "Run"], ascending=[False, False, True])
    return ordered.groupby("Model", sort=False).head(1).reset_index(drop=True)


def append_csv(path: Path, record: dict[str, Any], columns: list[str]) -> bool:
    """Append one record to a CSV file (header written when the file is new).

    Returns False when the file cannot be written (the session history still
    works in that case).
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists()
        pd.DataFrame([record], columns=columns).to_csv(
            path, mode="a", header=new_file, index=False, encoding="utf-8")
        return True
    except OSError:
        return False


def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


# ===========================================================================
# Streamlit side
# ===========================================================================
def _session():
    import streamlit as st
    st.session_state.setdefault(RUN_KEY, [])
    st.session_state.setdefault(PREDICTION_KEY, [])
    return st.session_state


def _dataset_name(s) -> str:
    meta = s.get("dataset_meta") or {}
    return str(meta.get("name") or "dataset")


def sync_runs(names: dict[str, str]) -> int:
    """Record every trained model that is not in the history yet.

    Called when the Evaluation or Prediction page opens, so a run is logged
    once its metrics exist, without touching the Modeling page code.
    `names` maps model_id -> display name. Returns the number of new runs.
    """
    s = _session()
    added = 0
    dataset = _dataset_name(s)
    for mid, result in (s.get("trained_models") or {}).items():
        metrics = (s.get("metrics") or {}).get(mid)
        if not metrics:
            continue
        if is_recorded(result):
            continue
        operations = list(s.get("prep_recipe_pre") or []) + list(s.get("prep_recipe_post") or [])
        record = make_run_record(len(s[RUN_KEY]) + 1, names.get(mid, mid), result, metrics,
                                 dataset, str(s.get("target")), operations)
        s[RUN_KEY].append(record)
        result[TOKEN] = uuid.uuid4().hex
        append_csv(RUNS_FILE, record, RUN_COLUMNS)
        added += 1
    return added


def record_prediction(model_name: str, input_row: dict[str, Any],
                      result: dict[str, Any]) -> dict[str, Any]:
    """Add one prediction to the history (session + CSV) and return the record."""
    s = _session()
    record = make_prediction_record(len(s[PREDICTION_KEY]) + 1, model_name, input_row,
                                    result, _dataset_name(s))
    s[PREDICTION_KEY].append(record)
    append_csv(PREDICTIONS_FILE, record, PREDICTION_COLUMNS)
    return record


def runs_frame() -> pd.DataFrame:
    return to_frame(_session()[RUN_KEY], RUN_COLUMNS)


def predictions_frame() -> pd.DataFrame:
    return to_frame(_session()[PREDICTION_KEY], PREDICTION_COLUMNS)


def clear_runs() -> None:
    """Empty the session history of runs (the CSV file on disk is kept)."""
    s = _session()
    s[RUN_KEY] = []
    # The models still in memory keep their stamp, so they are not re-added.


def clear_predictions() -> None:
    _session()[PREDICTION_KEY] = []
