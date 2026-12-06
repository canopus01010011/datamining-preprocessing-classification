"""Step 6 - Prediction: classify one new instance with a trained model.

The input form is generated from the feature columns the chosen model was
trained on: number inputs for numeric features, selectboxes for categorical.
Calls (through ui.safe, modules/prediction.py): input_schema() describes
the form (one field per training feature), predict_instance() returns the
predicted class with probabilities.

While modules/prediction.py is still a stub, a model that is really
implemented (KNN) still works: the form falls back to
ui.default_input_schema() and the prediction to
modules.classifiers.predict_one() (label + probabilities; confidence is the
probability of the predicted label).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import state
from ui import components as ui
from ui import safe


def render() -> None:
    ui.page_header("prediction", "Predict a new instance",
                   "Describe an instance, pick a trained model, and get its predicted class with confidence.")
    if not ui.require("prediction"):
        return

    s = st.session_state
    df = state.working_df()
    specs = {m["id"]: m for m in safe.registry("MODELS", show_pending=False)}
    trained = list(s.trained_models)
    best = max(trained, key=lambda mid: s.metrics.get(mid, {}).get("f1", 0))

    def name(mid: str) -> str:
        return specs.get(mid, {}).get("label", s.trained_models[mid].get("label", mid))

    left, right = st.columns([3, 2], gap="large")
    with left, ui.card("pred-form", "active"):
        ui.card_title("Instance", "Values default to each column's median or most frequent value.", "sliders")
        st.write("")
        # Display labels are the options themselves (mapped back to ids), so the
        # widget value stays a plain string.
        labels = {name(m) + (f"  \u00b7  F1 {s.metrics[m]['f1']:.2f}" if m in s.metrics else "")
                  + ("  \u2605 best" if m == best and m in s.metrics else ""): m for m in trained}
        by_id = {m: lab for lab, m in labels.items()}
        default = ui.remembered("pred-model", best)
        choice = st.selectbox("Model", list(labels), key="pred-model",
                              index=list(labels).index(by_id.get(default, by_id[best])))
        mid = labels[choice]
        ui.remember("pred-model", mid)
        features = [f for f in s.trained_models[mid]["features"] if f in df.columns]
        ok, schema = _schema(df, features, mid)
        if ok:
            st.button("Fill with a random row from the dataset", icon=":material/casino:",
                      key="pred-random", on_click=_fill_random, args=(df, schema))
            with st.form("pred-form-inner", border=False):
                row = _inputs(schema)
                submitted = st.form_submit_button("Predict", type="primary", icon=":material/bolt:",
                                                  width="stretch")
            if submitted:
                with st.spinner("Predicting..."):
                    ok, out = _predict(mid, row)
                if ok:
                    s.last_prediction = {"model_id": mid, "input": row, "result": out}

    with right:
        _result(s.last_prediction, name)


# --------------------------------------------------------------------------
def _schema(df: pd.DataFrame, features: list[str], mid: str) -> tuple[bool, Any]:
    """modules.prediction.input_schema(), or the interface's form for a real model."""
    title = "The input form could not be built"
    if safe.demo_mode() or not safe.is_real_model(mid):
        return safe.core("input_schema", df, features, error_title=title)
    ok, schema = safe.core("input_schema", df, features, error_title=title, quiet_pending=True)
    if ok or schema is not safe.PENDING:
        return ok, schema
    return True, ui.default_input_schema(df, features)


def _predict(mid: str, row: dict[str, Any]) -> tuple[bool, Any]:
    """modules.prediction.predict_instance(), or classifiers.predict_one() for a real model."""
    s = st.session_state
    trained = s.trained_models[mid]
    real = safe.is_real_model(mid)
    if not real:
        return safe.core("predict_instance", trained, row, error_title="Prediction failed")
    if not safe.demo_mode():
        ok, out = safe.core("predict_instance", trained, row, error_title="Prediction failed",
                            quiet_pending=True)
        if ok or out is not safe.PENDING:
            return ok, out
    ok, out = safe.core("predict_one", trained["model"], row, error_title="Prediction failed")
    if ok:
        probs = out.get("probabilities") or {out["label"]: 1.0}
        out = {**out, "probabilities": probs, "confidence": float(probs.get(out["label"], max(probs.values())))}
    return ok, out


def _key(feature: str) -> str:
    return f"pred-in-{feature}"


def _inputs(schema: list[dict[str, Any]]) -> dict[str, Any]:
    """Draw one widget per field of modules.prediction.input_schema()."""
    row: dict[str, Any] = {}
    cols = st.columns(2, gap="medium")
    for i, field in enumerate(schema):
        feat, key = field["name"], _key(field["name"])
        with cols[i % 2]:
            if field["kind"] == "numeric":
                is_int = bool(field.get("integer"))
                cast = int if is_int else float
                step = cast(field.get("step", 1 if is_int else 0.1))
                help_ = (f"Observed range: {field['min']:g} to {field['max']:g}"
                         if field.get("min") is not None and field.get("max") is not None else None)
                if key in st.session_state:
                    val = st.number_input(feat, key=key, help=help_, step=step)
                else:
                    val = st.number_input(feat, value=cast(ui.remembered(key, field["default"])),
                                          key=key, help=help_, step=step)
            else:
                options = [str(o) for o in field.get("options", [])] or ["-"]
                default = str(ui.remembered(key, field.get("default", options[0])))
                if st.session_state.get(key) not in options:
                    st.session_state.pop(key, None)
                if key in st.session_state:
                    val = st.selectbox(feat, options, key=key)
                else:
                    val = st.selectbox(feat, options, key=key,
                                       index=options.index(default) if default in options else 0)
            row[feat] = ui.remember(key, val)
    return row


def _fill_random(df: pd.DataFrame, schema: list[dict[str, Any]]) -> None:
    """Copy a random dataset row into the form (missing values -> field default)."""
    sample = df.sample(1).iloc[0]
    for field in schema:
        value = sample[field["name"]]
        if pd.isna(value):
            value = field["default"]
        if field["kind"] == "numeric":
            value = int(value) if field.get("integer") else round(float(value), 3)
        else:
            value = str(value)
            if value not in [str(o) for o in field.get("options", [])]:
                continue
        st.session_state[_key(field["name"])] = value
        ui.remember(_key(field["name"]), value)


def _result(pred: dict | None, name) -> None:
    if pred is None:
        ui.empty_state("No prediction yet", "Fill in the instance and press Predict to see the result here.",
                       "target")
        return
    out = pred["result"]
    probs: dict[str, float] = out["probabilities"]
    top = out.get("confidence", probs.get(out["label"], max(probs.values()) if probs else 1.0))
    model_name = name(pred["model_id"])
    ui._html(f"""
        <div class="q-result" role="status" aria-live="polite">
          <p class="q-overline">Predicted class</p>
          <div class="q-result__label">{ui.esc(out['label'])}</div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px">
            {ui.badge(f'{top:.0%} confidence', 'lime', 'check')}
          </div>
          <div class="q-result__meta">Model: {ui.esc(model_name)}</div>
        </div>
    """)
    st.write("")
    with ui.card("pred-probs"):
        ui.card_title("Class probabilities", "How confident the model is in each class.", "chart")
        labels = list(probs.keys())[::-1]
        values = [probs[c] for c in labels]
        colors = [ui.LIME if c == out["label"] else ui.STEEL for c in labels]
        fig = go.Figure(go.Bar(
            x=values, y=[f"{c}  ✓" if c == out["label"] else c for c in labels], orientation="h",
            marker_color=colors, text=[f"{v:.1%}" for v in values], textposition="outside",
            cliponaxis=False, hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        fig.update_layout(xaxis=dict(range=[0, 1.25], tickformat=".0%", showgrid=True,
                                     tickvals=[0, 0.25, 0.5, 0.75, 1]), yaxis_title=None,
                          showlegend=False)
        ui.plot(fig, key="pred-bars", height=max(180, 70 * len(labels)))
        st.caption("✓ marks the predicted class; exact percentages are printed on each bar.")
    with st.expander("Input used for this prediction", icon=":material/data_object:"):
        ui.styled_dataframe(pd.DataFrame([pred["input"]]), key="pred-input")
