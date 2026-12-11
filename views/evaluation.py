"""Step 5 - Evaluation: metrics, confusion matrix, report, model comparison.

Reads the modules.evaluation.compute_metrics() results stored at training
time (or the demo ones). The ranking for the comparison chart, table and
BEST badge is done here (macro F1, then accuracy): it is a display order,
not a computation. The "Run history" section at the bottom lists every
training run of the session (modules/history.py), so experiments survive a
retrain.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import state
from ui import components as ui
from ui import safe


def render() -> None:
    ui.page_header("evaluation", "Evaluate performance",
                   "Inspect each model on the held-out test set, then compare them side by side.")
    if not ui.require("evaluation"):
        return

    s = st.session_state
    order = [m["id"] for m in safe.registry("MODELS", show_pending=False)]
    trained = sorted(s.metrics, key=lambda m: order.index(m) if m in order else len(order))
    if not trained:
        ui.pending_card(safe.owner_file("modules.evaluation"), "compute_metrics",
                        "Models are trained, but no metrics were returned yet.")
        return
    specs = {m["id"]: m for m in safe.registry("MODELS", show_pending=False)}
    names = {mid: specs.get(mid, {}).get("short", s.trained_models[mid].get("label", mid))
             for mid in trained}
    table = _ranking(trained, names)
    best_id = table.iloc[0]["model_id"]
    hist = safe.real_module("modules.history")
    if hist is not None:
        hist.sync_runs({mid: specs.get(mid, {}).get("short", s.trained_models[mid].get("label", mid))
                        for mid in s.trained_models})

    # Model selector -------------------------------------------------------
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c1:
        first = best_id or trained[0]
        default = ui.remembered("eval-model", first)
        mid = st.segmented_control(
            "Model", trained, default=default if default in trained else first, key="eval-model",
            format_func=lambda m: f"{names[m]}  ★" if m == best_id else names[m],
        ) or first
        ui.remember("eval-model", mid)
    with c2:
        missing = [m for m in order if m not in s.metrics]
        if missing:
            st.button(f"Train {len(missing)} more", icon=":material/add:", width="stretch",
                      on_click=state.go_to, args=("modeling",), key="eval-more")
    if best_id:
        st.caption("★ marks the best model (highest macro F1-score).")

    m = s.metrics[mid]
    res = s.trained_models[mid]
    st.write("")

    # Metric cards ------------------------------------------------------------
    best = s.metrics.get(best_id)

    def foot(key: str) -> str:
        if best is None:
            return ""
        if mid == best_id:
            return ui.badge("Best", "lime", "spark")
        d = m[key] - best[key]
        return ui.badge(f"{d:+.1%} vs best", "outline")
    ui.metric_row([
        ui.metric_card("Accuracy", f"{m['accuracy']:.1%}", f"{res['n_test']} test rows", "target",
                       "electric", foot("accuracy")),
        ui.metric_card("Precision", f"{m['precision']:.1%}", "macro avg", "gauge", "violet", foot("precision")),
        ui.metric_card("Recall", f"{m['recall']:.1%}", "macro avg", "compass", "steel", foot("recall")),
        ui.metric_card("F1-score", f"{m['f1']:.1%}", "macro avg", "spark", "lime", foot("f1")),
    ])
    st.write("")

    # Confusion matrix + report ---------------------------------------------
    left, right = st.columns([1, 1], gap="large")
    with left, ui.card("cm"):
        ui.card_title("Confusion matrix", "Rows are true classes, columns are predictions.", "columns")
        _confusion_matrix(m)
    with right, ui.card("report"):
        ui.card_title("Classification report", "Per-class precision, recall and F1-score.", "rows")
        st.write("")
        report: pd.DataFrame = m["report"].reset_index().rename(columns={"index": "Class"})
        ui.styled_dataframe(report, key="eval-report", column_config={
            c: st.column_config.NumberColumn(c, format="%.3f")
            for c in ["Precision", "Recall", "F1-score"]
        } | {"Support": st.column_config.NumberColumn("Support", format="%d")})
        ui._html(ui.key_values([
            ("Macro precision", f"{m['precision']:.3f}"), ("Macro recall", f"{m['recall']:.3f}"),
            ("Macro F1-score", f"{m['f1']:.3f}"), ("Test instances", res["n_test"]),
        ]))

    # Comparison ------------------------------------------------------------
    ui.section_title("Model comparison", "All trained models on the same test split.", overline="Benchmark")
    if len(table) < 2:
        ui.banner("info", "Train at least two models to compare them.",
                  "Use “Train all” on the Modeling step for the full benchmark.")
    with ui.card("compare-chart"):
        ui.card_title("Scores by model", "Macro-averaged metrics, higher is better.", "chart")
        _comparison_chart(table)
    st.write("")
    bl, br = st.columns([1, 2], gap="large")
    with bl:
        best_row = table.iloc[0]
        ui._html(f"""
            <div class="q-result">
              <p class="q-overline">Best model</p>
              <div class="q-result__label">{ui.esc(best_row['Model'])}</div>
              <div class="q-result__meta">F1-score {best_row['F1-score']:.3f} &middot;
              accuracy {best_row['Accuracy']:.1%}</div>
              <div style="margin-top:12px">{ui.badge('Best', 'lime', 'spark')}</div>
            </div>
        """)
        st.write("")
        st.button("Make a prediction", type="primary", icon=":material/arrow_forward:", width="stretch",
                  key="eval-next", on_click=state.go_to, args=("prediction",))
    with br:
        ui.html_table(table.drop(columns=["model_id"]), highlight_index=0)
        st.caption("Sorted by F1-score, then accuracy. The best row carries a BEST badge.")

    if hist is not None:
        _run_history(hist)


def _run_history(hist) -> None:
    """Every training run of the session, with the evolution of the F1-score."""
    ui.section_title("Run history", "Every model trained in this session, oldest first. "
                     "Retraining adds a new row instead of overwriting the old result.",
                     overline="Historique")
    runs = hist.runs_frame()
    if runs.empty:
        ui.empty_state("No run recorded yet", "Train a model to start the history.", "history")
        return

    left, right = st.columns([3, 2], gap="large")
    with left, ui.card("run-evolution"):
        ui.card_title("F1-score across runs", "One line per algorithm: did the last change help?",
                      "chart")
        fig = go.Figure()
        for (model, group), color in zip(runs.groupby("Model", sort=False), ui.CHART_SEQUENCE * 4):
            fig.add_scatter(x=group["Run"], y=group["F1-score"], mode="lines+markers", name=model,
                            line=dict(color=color, width=2.5), marker=dict(size=8, color=color),
                            customdata=group[["Parameters", "Accuracy"]].to_numpy(),
                            hovertemplate=(f"{model} · run %{{x}}<br>F1 %{{y:.3f}} · accuracy "
                                           "%{customdata[1]:.3f}<br>%{customdata[0]}<extra></extra>"))
        fig.update_layout(xaxis=dict(title="Run", dtick=1), yaxis=dict(title="Macro F1-score",
                          tickformat=".0%"), legend=dict(orientation="h", y=-0.25))
        ui.plot(fig, key="eval-run-evolution", height=320)
    with right, ui.card("run-best"):
        ui.card_title("Best run of each model", "Highest macro F1-score, then accuracy.", "spark")
        best = hist.best_run_per_model(runs)[["Model", "Run", "Parameters", "F1-score", "Accuracy"]]
        ui.styled_dataframe(best, key="eval-run-best", column_config={
            "F1-score": st.column_config.NumberColumn(format="%.3f"),
            "Accuracy": st.column_config.NumberColumn(format="%.3f")})

    st.write("")
    ui.styled_dataframe(runs, key="eval-run-table", column_config={
        c: st.column_config.NumberColumn(c, format="%.3f")
        for c in ["Accuracy", "Precision", "Recall", "F1-score", "Weighted F1"]})
    c1, c2, c3 = st.columns([1, 1, 2], vertical_alignment="center")
    c1.download_button("Download CSV", runs.to_csv(index=False).encode("utf-8"),
                       file_name="training_runs.csv", mime="text/csv", icon=":material/download:",
                       width="stretch", key="eval-run-download")
    c2.button("Clear history", icon=":material/delete:", width="stretch", key="eval-run-clear",
              on_click=hist.clear_runs, help="Empties the table of this session. "
              "The file history/training_runs.csv is kept.")
    c3.caption(f"{len(runs)} run(s). Also appended to history/training_runs.csv in the project folder.")


def _ranking(trained: list[str], names: dict[str, str]) -> pd.DataFrame:
    """Comparison table, best model first (macro F1, then accuracy)."""
    rows = [{"model_id": mid, "Model": names[mid],
             "Accuracy": st.session_state.metrics[mid]["accuracy"],
             "Precision": st.session_state.metrics[mid]["precision"],
             "Recall": st.session_state.metrics[mid]["recall"],
             "F1-score": st.session_state.metrics[mid]["f1"]} for mid in trained]
    return (pd.DataFrame(rows).sort_values(["F1-score", "Accuracy"], ascending=False)
            .reset_index(drop=True))


def _confusion_matrix(m: dict) -> None:
    labels = m["labels"]
    z = m["confusion_matrix"]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, colorscale=ui.SEQUENTIAL_SCALE, showscale=False,
        text=z, texttemplate="%{text}", textfont=dict(size=16), xgap=3, ygap=3,
        hovertemplate="True %{y} → predicted %{x}: %{z}<extra></extra>"))
    fig.update_xaxes(title_text="Predicted class", side="bottom", showgrid=False)
    fig.update_yaxes(title_text="True class", autorange="reversed", showgrid=False)
    ui.plot(fig, key="eval-cm", height=380)
    total = sum(map(sum, z))
    correct = sum(z[i][i] for i in range(len(z)))
    st.caption(f"Diagonal = correct predictions: {correct} of {total}.")


def _comparison_chart(table: pd.DataFrame) -> None:
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    fig = go.Figure()
    for metric, color in zip(metrics, ui.CHART_SEQUENCE):
        fig.add_bar(name=metric, x=table["Model"], y=table[metric], marker_color=color,
                    text=[f"{v:.2f}" for v in table[metric]], textposition="outside",
                    hovertemplate="%{x} · " + metric + ": %{y:.3f}<extra></extra>")
    lo = max(0.0, round(float(table[metrics].min().min()) - 0.1, 1))
    ticks = [round(lo + i * 0.05, 2) for i in range(int(round((1 - lo) / 0.05)) + 1)]
    fig.update_layout(barmode="group",
                      yaxis=dict(range=[lo, 1.08], tickvals=ticks[::2] if len(ticks) > 8 else ticks,
                                 tickformat=".0%"),
                      xaxis_title=None, yaxis_title=None, bargroupgap=0.08)
    ui.plot(fig, key="eval-compare", height=380)
