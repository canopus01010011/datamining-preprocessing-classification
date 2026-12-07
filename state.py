"""
state.py - the single source of truth for st.session_state.

Every key the app reads or writes is declared in `DEFAULTS` below, with its
type and meaning. Views never invent new keys; they import helpers from here.

    Key               Type                          Meaning
    ----------------  ----------------------------  ---------------------------------
    step              str                           id of the page being displayed
    visited           set[str]                      step ids the user has opened
    raw_df            pd.DataFrame | None           dataset exactly as imported
    dataset_meta      dict | None                   name, format, size_kb, source, loaded_at
    source_id         str | None                    id of the last upload parsed successfully (avoids re-parsing)
    processed_df      pd.DataFrame | None           dataset after preprocessing (starts = raw_df)
    history           list[dict]                    applied operations, oldest first:
                                                    {op_id, label, params, summary, at}
    snapshots         list[pd.DataFrame]            processed_df BEFORE each history item (Undo)
    target            str | None                    class column chosen on the Modeling page
    test_size         float                         held-out share, 0.1 - 0.5
    trained_models    dict[str, dict]               model_id -> modules.classifiers.train_model() result
    metrics           dict[str, dict]               model_id -> modules.evaluation.compute_metrics()
    last_prediction   dict | None                   {model_id, input, result} of the last prediction
    flash             list[tuple[str, str]]         (kind, message) toasts shown after a rerun

Widget keys (managed by Streamlit, prefixed per page: "exp-", "prep-", "hp-",
"model-", "eval-", "pred-") are UI-only. "_keep:<widget key>" entries mirror
parameter widgets so values survive page switches (ui.components.remember).
"""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

# Navigation locking.
#   False (default): a step is locked in the sidebar until its prerequisite
#                    exists (data for steps 2-4, a trained model for 5-6).
#   True:            every step can be opened at any time (review mode). A page
#                    whose prerequisite is missing shows a "No dataset yet" /
#                    "No trained model yet" card instead of its content.
UNLOCK_ALL_STEPS: bool = False

DEFAULTS: dict[str, Any] = {
    "step": "import",
    "visited": set(),
    "raw_df": None,
    "dataset_meta": None,
    "source_id": None,
    "processed_df": None,
    "history": [],
    "snapshots": [],
    "target": None,
    "test_size": 0.2,
    "trained_models": {},
    "metrics": {},
    "last_prediction": None,
    "flash": [],
}

# Ordered workflow. "requires" names the prerequisite checked by is_unlocked().
STEPS: list[dict[str, str]] = [
    {"id": "import", "label": "Import", "hint": "Load a dataset", "requires": ""},
    {"id": "exploration", "label": "Exploration", "hint": "Understand the data", "requires": "data"},
    {"id": "preprocessing", "label": "Preprocessing", "hint": "Clean and transform", "requires": "data"},
    {"id": "modeling", "label": "Modeling", "hint": "Train classifiers", "requires": "data"},
    {"id": "evaluation", "label": "Evaluation", "hint": "Compare performance", "requires": "models"},
    {"id": "prediction", "label": "Prediction", "hint": "Classify a new instance", "requires": "models"},
]
STEP_IDS = [s["id"] for s in STEPS]


def init_state() -> None:
    """Create every missing key with a fresh copy of its default."""
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = copy.deepcopy(value)


# --- Navigation -----------------------------------------------------------

def step_info(step_id: str) -> dict[str, Any]:
    """Registry entry plus its 1-based number."""
    idx = STEP_IDS.index(step_id)
    return {**STEPS[idx], "num": idx + 1}


def has_data() -> bool:
    return st.session_state.raw_df is not None


def has_models() -> bool:
    return bool(st.session_state.trained_models)


def is_unlocked(step_id: str) -> bool:
    req = step_info(step_id)["requires"]
    if req == "data":
        return has_data()
    if req == "models":
        return has_models()
    return True


def is_done(step_id: str) -> bool:
    s = st.session_state
    if step_id == "import":
        return has_data()
    if step_id in ("exploration", "preprocessing", "evaluation"):
        return step_id in s.visited and is_unlocked(step_id)
    if step_id == "modeling":
        return has_models()
    if step_id == "prediction":
        return s.last_prediction is not None
    return False


def step_status(step_id: str) -> str:
    """One of "current", "done", "todo", "locked" (never "locked" if UNLOCK_ALL_STEPS)."""
    if st.session_state.step == step_id:
        return "current"
    if not is_unlocked(step_id):
        return "todo" if UNLOCK_ALL_STEPS else "locked"
    return "done" if is_done(step_id) else "todo"


def go_to(step_id: str) -> None:
    """Navigate (use as an on_click callback; no st.rerun needed)."""
    if step_id in STEP_IDS:
        st.session_state.step = step_id


def mark_visited(step_id: str) -> None:
    st.session_state.visited.add(step_id)


# --- Dataset lifecycle ----------------------------------------------------

def set_dataset(df: pd.DataFrame, meta: dict[str, Any]) -> None:
    """Install a newly imported dataset and reset everything downstream."""
    s = st.session_state
    s.raw_df = df
    s.processed_df = df.copy()
    s.dataset_meta = {**meta, "loaded_at": datetime.now().strftime("%H:%M")}
    s.history, s.snapshots = [], []
    s.target = None
    s.visited = {"import"}
    clear_models()


def clear_dataset() -> None:
    """Forget the dataset and every result derived from it."""
    for key in ("raw_df", "processed_df", "dataset_meta", "target"):
        st.session_state[key] = None
    st.session_state.history, st.session_state.snapshots = [], []
    st.session_state.visited = set()
    clear_models()


def working_df() -> pd.DataFrame | None:
    """The dataset every downstream step should use (processed if any)."""
    s = st.session_state
    return s.processed_df if s.processed_df is not None else s.raw_df


def clear_models() -> None:
    st.session_state.trained_models = {}
    st.session_state.metrics = {}
    st.session_state.last_prediction = None


# --- Preprocessing history ------------------------------------------------

def push_operation(new_df: pd.DataFrame, record: dict[str, Any]) -> None:
    """Commit a preprocessing result and remember how to undo it."""
    s = st.session_state
    s.snapshots.append(s.processed_df)
    s.history.append({**record, "at": datetime.now().strftime("%H:%M:%S")})
    s.processed_df = new_df
    _invalidate_models_after_data_change()


def undo_operation() -> None:
    s = st.session_state
    if s.snapshots:
        s.processed_df = s.snapshots.pop()
        s.history.pop()
        _invalidate_models_after_data_change()


def reset_processing() -> None:
    s = st.session_state
    if s.raw_df is not None:
        s.processed_df = s.raw_df.copy()
    s.history, s.snapshots = [], []
    _invalidate_models_after_data_change()


def _invalidate_models_after_data_change() -> None:
    s = st.session_state
    if s.target is not None and s.processed_df is not None and s.target not in s.processed_df.columns:
        s.target = None
    if s.trained_models:
        clear_models()
        flash("warning", "The data changed, so previously trained models were cleared.")


# --- Flash messages (toasts that survive a rerun) -------------------------

def flash(kind: str, message: str) -> None:
    """Queue a toast. kind: "success" | "info" | "warning" | "error"."""
    st.session_state.flash.append((kind, message))


def pop_flash() -> list[tuple[str, str]]:
    items, st.session_state.flash = st.session_state.flash, []
    return items
