from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import state
from ui import components as ui
from ui import safe


def render() -> None:
    ui.page_header("modeling", "Train classifiers",
                   "Choose what to predict, how much data to hold out, then train one or all algorithms.")
    if not ui.require("modeling"):
        return

    df = state.working_df()
    s = st.session_state
    target = _setup_card(df)
    models = safe.registry("MODELS", show_pending=False)
    ready = target is not None and bool(models)

    h1, h2 = st.columns([3, 1], vertical_alignment="bottom")
    with h1:
        caption = (f"{len(models)} classifier{'s' * (len(models) != 1)}. "
                   "Expand a card to tune its hyperparameters." if models else
                   "No classifier registered yet.")
        ui.section_title("Algorithms", caption, overline="Models")
    with h2:
        with st.container(key="cta-lime-trainall"):
            train_all = st.button("Train all", icon=":material/bolt:", width="stretch",
                                  disabled=not ready, key="train-all")
    progress_slot = st.container()
    if not models:
        ui.pending_card(safe.owner_file("modules.classifiers"), "MODELS", is_registry=True)
        return

    requested: list[str] = [m["id"] for m in models] if train_all else []
    all_params: dict[str, dict] = {}
    missing = [EXPECTED[m] for m in EXPECTED if m not in {x["id"] for x in models}]
    slots: list[dict | None] = list(models) + ([None] if missing else [])
    for row_start in range(0, len(slots), 2):
        cols = st.columns(2, gap="medium")
        for col, spec in zip(cols, slots[row_start:row_start + 2]):
            with col:
                if spec is None:
                    _missing_card(missing)
                    continue
                clicked, all_params[spec["id"]] = _model_card(spec, ready, df, target)
                if clicked and spec["id"] not in requested:
                    requested.append(spec["id"])

    if requested and ready:
        with progress_slot:
            _train(requested, {m["id"]: m for m in models}, df, target, all_params, s.test_size)

    _trees_section(models)

    if state.has_models():
        st.write("")
        _, c = st.columns([3, 1])
        c.button("Continue to Evaluation", type="primary", icon=":material/arrow_forward:",
                 width="stretch", key="model-next", on_click=state.go_to, args=("evaluation",))


EXPECTED = {"knn": ("KNN", "modules/algos/knn.py"),
            "naive_bayes": ("Naive Bayes", "modules/algos/naive_bayes.py"),
            "c45": ("C4.5", "modules/algos/c45.py"),
            "cart": ("CART", "modules/algos/cart.py")}


def _missing_card(missing: list[tuple[str, str]]) -> None:
    names = [n for n, _ in missing]
    listing = ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]
    ui.pending_card(
        listing, "MODELS",
        body="Not implemented yet. A card appears here automatically once each algorithm "
             "is implemented and registered in MODELS (modules/classifiers.py).",
        detail="Files: " + ", ".join(f for _, f in missing))


def _on_setup_change() -> None:
    st.session_state.target = st.session_state["model-target"]
    st.session_state.test_size = st.session_state["model-test"] / 100
    if st.session_state.trained_models:
        state.clear_models()
        state.flash("warning", "Setup changed, so trained models were cleared. Train them again.")


def _setup_card(df: pd.DataFrame) -> str | None:
    s = st.session_state
    columns = [str(c) for c in df.columns]
    if s.target not in columns:
        s.target = ui.guess_target(df)
    if st.session_state.get("model-target") not in columns:
        st.session_state.pop("model-target", None)

    with ui.card("setup"):
        ui.card_title("Training setup", "The target is the class to predict; all other columns are features.",
                      "target")
        st.write("")
        c1, c2, c3 = st.columns([2, 2, 1.4], gap="large", vertical_alignment="bottom")
        c1.selectbox("Target column", columns, index=columns.index(s.target) if s.target in columns else 0,
                     key="model-target", on_change=_on_setup_change,
                     help="The class attribute the models will learn to predict.")
        c2.slider("Test set size", 10, 50, int(round(s.test_size * 100)), step=5, format="%d%%",
                  key="model-test", on_change=_on_setup_change,
                  help="Share of rows held out to evaluate the models.")
        s.target = s["model-target"]
        s.test_size = s["model-test"] / 100
        n = len(df)
        n_test = math.ceil(n * s.test_size)
        c3.markdown(ui.badge(f"Train {n - n_test}", "electric") + " " +
                    ui.badge(f"Test {n_test}", "violet"), unsafe_allow_html=True)

        y = df[s.target]
        n_classes = y.nunique(dropna=True)
        if pd.api.types.is_numeric_dtype(y) and n_classes > 20:
            ui.banner("warning", f"'{s.target}' looks continuous ({n_classes} distinct values).",
                      "Classification needs a categorical target. Pick another column or discretize it.")
        elif n_classes < 2:
            ui.banner("error", f"'{s.target}' has a single class.", "Choose a column with at least two classes.")
            return None
        cats = [c for c in ui.categorical_columns(df) if c != s.target]
        if cats:
            ui.banner("info", f"Categorical features detected: {', '.join(cats)}.",
                      "Distance-based models such as KNN usually need them encoded "
                      "(Preprocessing → Categorical encoding).")
    return s.target


def _model_card(spec: dict, ready: bool, df: pd.DataFrame, target: str | None) -> tuple[bool, dict]:
    s = st.session_state
    result = s.trained_models.get(spec["id"])
    metrics = s.metrics.get(spec["id"])
    if result and metrics:
        status = ui.badge(f"Trained · {metrics['accuracy']:.1%}", "lime", "check")
    elif result:
        status = ui.badge("Trained", "lime", "check")
    else:
        status = ui.badge("Not trained", "outline")

    with ui.card(f"model-{spec['id']}", "done" if result else ""):
        ui.card_title(spec["label"], spec["description"], "tree" if spec["is_tree"] else "cpu", status)
        ui._html(f'<div class="q-badges" style="margin:12px 0 4px">{ui.badge(spec["family"], "soft")}'
                 f'{ui.badge(spec["short"], "outline")}</div>')
        if spec["id"] == "knn":
            _knn_warning()
        with st.expander("Hyperparameters", icon=":material/tune:"):
            if spec.get("params"):
                params = ui.render_params(spec["params"], key_prefix=f"hp-{spec['id']}")
            else:
                params = {}
                st.caption("No hyperparameter declared yet (PARAMS is empty in the algorithm file).")
        if spec["id"] == "knn":
            _choose_k(df, target, params, ready)
        if result:
            _trained_summary(spec, result, metrics)
        st.write("")
        clicked = st.button("Retrain" if result else f"Train {spec['short']}",
                            icon=":material/refresh:" if result else ":material/play_arrow:",
                            type="secondary" if result else "primary", width="stretch",
                            disabled=not ready, key=f"train-{spec['id']}")
    return clicked, params


def _trained_summary(spec: dict, result: dict, metrics: dict | None) -> None:
    used = ", ".join(f"{k} = {v}" for k, v in (result.get("params") or {}).items())
    ui.banner("success", f"{spec['short']} trained on {result['n_train']} rows, tested on {result['n_test']}",
              f"{used + ' · ' if used else ''}{result['train_time_s']} s at {result['trained_at']}.")
    if not metrics:
        st.caption("Metrics appear on the Evaluation step once modules/evaluation.py is implemented.")


_K_KEY = "hp-knn-k"
_CURVE_KEY = "knn_curve"


def _knn_warning() -> None:
    ui.banner("warning", "KNN is distance-based",
              "Features must be numeric, without missing values and on the same scale: "
              "encode and normalize them on the Preprocessing step.")
    st.button("Go to Preprocessing", icon=":material/arrow_back:", key="knn-to-prep",
              on_click=state.go_to, args=("preprocessing",))


def _curve_signature(df: pd.DataFrame, target: str | None, params: dict) -> tuple:
    s = st.session_state
    return (id(df), len(s.history), target, s.test_size, params.get("metric"))


def _use_k(k: int) -> None:
    st.session_state[_K_KEY] = int(k)
    ui.remember(_K_KEY, int(k))


def _knn_blockers(df: pd.DataFrame, target: str | None) -> list[str]:
    if not target or target not in df.columns:
        return ["Choose a target column in Training setup."]
    X = df.drop(columns=[target])
    problems = []
    text_cols = [str(c) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if text_cols:
        problems.append(f"Encode these text columns (Categorical encoding) or drop them: "
                        f"{', '.join(text_cols)}.")
    missing = X.isna().sum()
    missing = missing[missing > 0]
    if len(missing):
        problems.append("Handle the missing values (Handle missing values) in: "
                        + ", ".join(f"{c} ({n})" for c, n in missing.items()) + ".")
    n_target_missing = int(df[target].isna().sum())
    if n_target_missing:
        problems.append(f"Remove the {n_target_missing} row(s) where the target '{target}' is missing.")
    return problems


def _compute_curve(df: pd.DataFrame, target: str, params: dict, sig: tuple) -> None:
    s = st.session_state
    curve = None
    with st.spinner("Cross-validating KNN for k = 1 to 20..."):
        ok, parts = safe.core("split_data", df, target, s.test_size,
                              error_title="The data could not be split")
        if ok:
            X_train, _, y_train, _ = parts
            ok, curve = safe.core("accuracy_vs_k", X_train, y_train, 20,
                                  params.get("metric", "euclidean"),
                                  error_title="The accuracy curve could not be computed")
    s[_CURVE_KEY] = {"sig": sig, "data": curve if ok else None}


def _choose_k(df: pd.DataFrame, target: str | None, params: dict, ready: bool) -> None:
    s = st.session_state
    with st.expander("Choose k: accuracy vs k", icon=":material/insights:", expanded=True):
        st.caption("As in TP 2: for k = 1 to 20, 5-fold cross-validation on the training set "
                   "(same split as training, distance chosen in Hyperparameters), then the mean "
                   "accuracy per k. The best k is the highest point of the curve.")
        blockers = _knn_blockers(df, target)
        if blockers:
            ui.banner("warning", "The curve appears once the data is ready for KNN",
                      " ".join(f"{i}. {p}" for i, p in enumerate(blockers, 1)))
            st.button("Fix it on Preprocessing", icon=":material/arrow_back:", key="knn-curve-to-prep",
                      on_click=state.go_to, args=("preprocessing",), width="stretch")
            return

        sig = _curve_signature(df, target, params)
        saved = s.get(_CURVE_KEY)
        if not saved or saved["sig"] != sig:
            _compute_curve(df, target, params, sig)
            saved = s.get(_CURVE_KEY)
        curve = saved["data"] if saved else None
        if curve is None or curve.empty:
            return
        best = curve.loc[curve["accuracy"].idxmax()]
        best_k, best_acc = int(best["k"]), float(best["accuracy"])
        current = s.get(_K_KEY, params.get("k"))
        current_row = curve[curve["k"] == current]
        current_acc = float(current_row["accuracy"].iloc[0]) if len(current_row) else None

        ui.metric_row([
            ui.metric_card("Best k", best_k, f"{best_acc:.1%} mean accuracy", "target", "lime"),
            ui.metric_card("Current k", current if current is not None else "-",
                           f"{current_acc:.1%} mean accuracy" if current_acc is not None else "outside 1 to 20",
                           "sliders", "electric"),
        ])
        st.write("")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=curve["k"], y=curve["accuracy"], mode="lines+markers", name="Mean accuracy",
            line=dict(color=ui.ELECTRIC, width=2.5), marker=dict(size=6, color=ui.ELECTRIC),
            hovertemplate="k = %{x}<br>mean accuracy = %{y:.1%}<extra></extra>"))
        if current_acc is not None and current != best_k:
            fig.add_trace(go.Scatter(
                x=[current], y=[current_acc], mode="markers", name="Current k",
                marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(color=ui.CARBON, width=2)),
                hovertemplate="Current k = %{x}<br>mean accuracy = %{y:.1%}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=[best_k], y=[best_acc], mode="markers+text", name="Best k",
            marker=dict(size=16, color=ui.LIME, symbol="star", line=dict(color=ui.CARBON, width=1.5)),
            text=[f"Best k = {best_k} · {best_acc:.1%}"],
            textposition=("top right" if best_k <= len(curve) / 3 else
                          "top left" if best_k >= 2 * len(curve) / 3 else "top center"),
            textfont=dict(color=ui.CARBON, size=12),
            hovertemplate="Best k = %{x}<br>mean accuracy = %{y:.1%}<extra></extra>"))
        fig.add_vline(x=best_k, line=dict(color=ui.LIME, width=2, dash="dash"))
        lo = max(0.0, float(curve["accuracy"].min()) - 0.05)
        fig.update_layout(showlegend=False, margin=dict(l=8, r=8, t=24, b=8),
                          xaxis=dict(title="k (number of neighbors)", dtick=1 if len(curve) <= 15 else 2,
                                     range=[0.5, len(curve) + 0.5]),
                          yaxis=dict(title="Mean accuracy (5-fold CV)", tickformat=".0%",
                                     range=[lo, 1.08],
                                     tickvals=[t / 20 for t in range(math.ceil(lo * 20), 21)]))
        ui.plot(fig, key="knn-curve", height=300)
        st.caption("On a tie, the smallest k is kept.")
        st.button(f"Use best k (k = {best_k})", icon=":material/check:", key="knn-use-best",
                  type="primary", width="stretch", disabled=current == best_k,
                  on_click=_use_k, args=(best_k,),
                  help="Sets the k slider in Hyperparameters. Train or retrain KNN afterwards.")


def _train(model_ids: list[str], specs: dict[str, dict], df: pd.DataFrame, target: str,
           all_params: dict[str, dict], test_size: float) -> None:
    s = st.session_state
    n = len(model_ids)
    failures = 0
    with st.status(f"Training {n} model{'s' * (n > 1)}...", expanded=True) as status:
        bar = st.progress(0.0)
        for i, mid in enumerate(model_ids):
            spec = specs[mid]
            st.write(f"Training **{spec['label']}**...")
            ok, res = safe.core("train_model", mid, df, target, all_params[mid], test_size,
                                error_title=f"{spec['label']} could not be trained")
            if ok:
                s.trained_models[mid] = res
                ok_m, met = safe.core("compute_metrics", res["y_test"], res["y_pred"], res["classes"],
                                      error_title=f"Metrics for {spec['label']} failed",
                                      quiet_pending=True)
                if ok_m:
                    s.metrics[mid] = met
                else:
                    s.metrics.pop(mid, None)
                    if met is not safe.PENDING:
                        failures += 1
            else:
                failures += 1
            bar.progress((i + 1) / n, text=f"{i + 1} of {n} done")
        if failures:
            status.update(label=f"{n - failures} of {n} trained, {failures} failed", state="error",
                          expanded=True)
        else:
            status.update(label="Training complete", state="complete", expanded=False)
    if not failures:
        state.flash("success", f"{n} model{'s' * (n > 1)} trained.")
        st.rerun()


def _trees_section(models: list[dict]) -> None:
    trees = [m for m in models if m.get("is_tree")]
    if not trees:
        return
    trained = [m for m in trees if m["id"] in st.session_state.trained_models]
    ui.section_title("Decision trees", "Structure learned by the tree-based models.", overline="Visualization")
    if not trained:
        ui.empty_state("No tree to show yet",
                       f"Train {' or '.join(m['short'] for m in trees)} to see the learned decision rules.",
                       "tree")
        return
    tabs = st.tabs([f":material/account_tree: {m['short']}" for m in trained])
    for tab, spec in zip(tabs, trained):
        with tab, ui.card(f"tree-{spec['id']}"):
            dot = st.session_state.trained_models[spec["id"]].get("tree_dot")
            if dot:
                st.graphviz_chart(dot, width="stretch")
                st.caption("Leaves (Lime) show the predicted class; each node lists its split rule.")
            else:
                ui.banner("info", "No tree structure returned", "train_model() did not provide 'tree_dot'.")