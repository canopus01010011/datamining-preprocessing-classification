"""Step 3 - Preprocessing.

* Techniques: the picker and every parameter widget are GENERATED from the
  PREPROCESSING_OPS registry (modules/preprocessing.py, or ui/demo_data.py in
  DEMO_MODE). Do not hard-code techniques here. Each technique's "apply"
  function is called through ui.safe.safe_call.
* Type correction: the teammate's REAL panel from modules/explore.py
  (type_correction_panel + apply_type_changes), committed to the same history.
* History: timeline with Undo / Reset for both.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import state
from ui import components as ui
from ui import safe

_HIGHLIGHT = "background-color: rgba(198, 240, 74, 0.35); color: #101114;"  # Lime tint, Carbon text


def render() -> None:
    ui.page_header("preprocessing", "Prepare your data",
                   "Pick a technique, tune it, preview the effect, then apply. Every step can be undone.")
    if not ui.require("preprocessing"):
        return

    df = state.working_df()
    ops = safe.registry("PREPROCESSING_OPS")   # shows a "Waiting for" card when empty
    if ops:
        left, right = st.columns([5, 7], gap="large")
        with left:
            op = _technique_picker(ops)
            st.write("")
            params = _parameters_card(op, df)
        with right:
            _preview_card(op, df, params)

    _type_correction_section(df)
    _history_section()


# --------------------------------------------------------------------------
def _type_correction_section(df: pd.DataFrame) -> None:
    ui.section_title("Type correction", "Convert columns that were read with the wrong type "
                     "(for example numbers stored as text).", overline="Column types")
    explore = safe.real_module("modules.explore")
    if explore is None:
        return
    left, right = st.columns([3, 2], gap="large")
    with left, ui.card("types"):
        ui.card_title("Convert column types", "The preview counts values that would become missing.",
                      "sliders")
        st.write("")
        try:
            changes = explore.type_correction_panel(df, key="prep_types")
        except Exception as exc:  # noqa: BLE001 - never show a traceback
            changes = None
            ui.banner("error", "Type correction unavailable",
                      "modules/explore.py raised an error for this dataset.")
            with st.expander("Technical details"):
                st.caption(f"{type(exc).__name__}: {exc}")
        if changes:
            try:
                new_df = explore.apply_type_changes(df, changes)
            except ValueError as exc:
                ui.banner("error", "Conversion failed", str(exc))
            else:
                target_type = next(iter(changes.values()))
                state.push_operation(new_df, {
                    "op_id": "type_correction", "label": "Type correction",
                    "params": {"columns": list(changes), "to": target_type},
                    "summary": ui.summarize_diff(df, new_df),
                })
                state.flash("success", f"Converted {', '.join(changes)} to {target_type}.")
                st.rerun()
    with right, ui.card("dtypes"):
        ui.card_title("Current types", f"{df.shape[1]} columns", "columns")
        st.write("")
        types = pd.DataFrame({"Column": [str(c) for c in df.columns],
                              "Type": [str(t) for t in df.dtypes],
                              "Missing": [int(n) for n in df.isna().sum()]})
        ui.styled_dataframe(types, key="prep-dtypes", height=min(38 + 35 * len(types), 320))


# --------------------------------------------------------------------------
def _technique_picker(registry: list[dict]) -> dict:
    by_id = {o["id"]: o for o in registry}
    categories = list(dict.fromkeys(o["category"] for o in registry))
    with ui.card("picker"):
        ui.card_title("Techniques", f"{len(registry)} available, grouped by category", "wand")
        cat = st.segmented_control("Category", ["All"] + categories, default="All",
                                   key="prep-cat", label_visibility="collapsed") or "All"
        if cat not in categories:
            cat = "All"
        ops = [o for o in registry if cat == "All" or o["category"] == cat]
        ids = [o["id"] for o in ops]
        if st.session_state.get("prep-op") not in ids:
            st.session_state.pop("prep-op", None)
        with st.container(key="op-picker"):
            op_id = st.radio(
                "Technique", ids, key="prep-op", label_visibility="collapsed",
                format_func=lambda i: f"{by_id[i].get('icon', '')}  {by_id[i]['label']}",
                captions=[o["category"] for o in ops] if cat == "All" else None,
            )
    return by_id[op_id]


def _parameters_card(op: dict, df: pd.DataFrame) -> dict:
    with ui.card("params", "active"):
        ui.card_title(op["label"], op["description"], "sliders", ui.badge(op["category"], "violet"))
        st.write("")
        if op["params"]:
            params = ui.render_params(op["params"], key_prefix=f"prep-{op['id']}", df=df)
        else:
            params = {}
            st.caption("This technique has no parameters.")
        st.write("")
        if st.button(f"Apply {op['label'].lower()}", type="primary", icon=":material/check:",
                     width="stretch", key="prep-apply"):
            with st.spinner("Applying..."):
                ok, new_df = safe.call(op["apply"], df.copy(), **params,
                                       error_title=f"Could not apply {op['label'].lower()}")
            if ok and not isinstance(new_df, pd.DataFrame):
                ui.banner("error", f"Could not apply {op['label'].lower()}",
                          "The technique did not return a table (see INTEGRATION_GUIDE.md).")
            elif ok:
                state.push_operation(new_df, {
                    "op_id": op["id"], "label": op["label"], "params": params,
                    "summary": ui.summarize_diff(df, new_df),
                })
                state.flash("success", f"{op['label']} applied.")
                st.rerun()
    return params


def _preview_card(op: dict, df: pd.DataFrame, params: dict) -> None:
    with ui.card("preview"):
        ui.card_title("Before / after preview", "What applying the current settings would change.",
                      "compass", ui.badge("Live preview", "soft"))
        st.write("")
        ok, after = safe.call(op["apply"], df.copy(), **params,
                              error_title="Adjust the parameters to see a preview")
        if not ok:
            return
        if not isinstance(after, pd.DataFrame):
            ui.banner("error", "Preview unavailable", "The technique did not return a table.")
            return

        summary = ui.summarize_diff(df, after)
        ui.diff_summary(summary)
        st.write("")
        t_after, t_before = st.tabs([":material/auto_awesome: After", ":material/history: Before"])
        rows = _rows_to_show(df, after)
        with t_after:
            ui.styled_dataframe(_highlight(df, after, rows), key="prep-after", height=390)
            st.caption("Changed cells are highlighted and listed above. Rows that change are shown first.")
        with t_before:
            before_rows = [r for r in rows if r in df.index] or list(df.index[:10])
            ui.styled_dataframe(df.loc[before_rows].style.format(precision=3), key="prep-before",
                                height=390)


def _rows_to_show(before: pd.DataFrame, after: pd.DataFrame, n: int = 10) -> list:
    """Index labels of up to n rows, rows whose values change first."""
    common_cols = [c for c in after.columns if c in before.columns]
    same_index = after.index.equals(before.index)
    if not same_index or not common_cols:
        return list(after.index[:n])
    b, a = before[common_cols], after[common_cols]
    changed = ~((a == b) | (a.isna() & b.isna())).all(axis=1)
    if len(after.columns) != len(common_cols):          # new columns -> every row "changes"
        return list(after.index[:n])
    first = list(after.index[changed])[:n]
    rest = [i for i in after.index if i not in set(first)][: n - len(first)]
    return first + rest


def _highlight(before: pd.DataFrame, after: pd.DataFrame, rows: list):
    """Styler of `after.loc[rows]` with changed cells (or new columns) highlighted."""
    view = after.loc[rows]

    def mark(frame: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
        for col in frame.columns:
            if col not in before.columns:
                styles[col] = _HIGHLIGHT
                continue
            if not after.index.equals(before.index):
                continue
            old = before.loc[frame.index, col]
            new = frame[col]
            diff = ~((old.astype(str) == new.astype(str)) | (old.isna() & new.isna()))
            styles.loc[diff, col] = _HIGHLIGHT
        return styles

    return view.style.apply(mark, axis=None).format(precision=3)


# --------------------------------------------------------------------------
def _history_section() -> None:
    history = st.session_state.history
    ui.section_title("History", "Operations are applied in order to a working copy. "
                     "The original import is never modified.", overline="Timeline")
    c1, c2 = st.columns([3, 1], gap="large")
    with c1, ui.card("history"):
        if history:
            ui.timeline(history)
        else:
            ui._html('<p style="color:var(--q-steel);margin:0">No operation applied yet. '
                     "The dataset is identical to the imported file.</p>")
    with c2:
        st.button("Undo last", icon=":material/undo:", width="stretch", key="prep-undo",
                  disabled=not history, on_click=_undo)
        with st.popover("Reset all", icon=":material/restart_alt:", width="stretch",
                        disabled=not history):
            st.markdown("**Reset to the imported data?**")
            st.caption(f"This removes all {len(history)} operation(s). Trained models are cleared too.")
            st.button("Yes, reset", type="primary", key="prep-reset", on_click=_reset,
                      width="stretch")
        st.write("")
        st.button("Continue to Modeling", type="primary", icon=":material/arrow_forward:",
                  width="stretch", key="prep-next", on_click=state.go_to, args=("modeling",))


def _undo() -> None:
    label = st.session_state.history[-1]["label"] if st.session_state.history else ""
    state.undo_operation()
    state.flash("info", f"Undid: {label}.")


def _reset() -> None:
    state.reset_processing()
    state.flash("info", "All operations removed. Back to the imported data.")
