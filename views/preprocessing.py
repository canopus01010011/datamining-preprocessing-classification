from __future__ import annotations

import pandas as pd
import streamlit as st

import state
from ui import components as ui
from ui import safe
from modules import preprocessing as prep

_HIGHLIGHT = "background-color: rgba(198, 240, 74, 0.35); color: #101114;"


def render() -> None:
    ui.page_header("preprocessing", "Prepare your data",
                   "Pick a technique, tune it, preview the effect, then apply. Every step can be undone.")
    if not ui.require("preprocessing"):
        return

    df = state.working_df()
    ops = safe.registry("PREPROCESSING_OPS")
    if ops:
        ops = [dict(
            id="type_correction",
            label="Type correction",
            description="Detect incorrect column types or choose the desired type manually.",
            category="Data types",
            icon=":material/data_object:",
            params=[],
            apply=None,
        )] + ops

        ui.banner("info", "How preprocessing is applied",
                  "Live operations change the working dataset immediately. Training-fitted "
                  "operations are learned on the training split only, which prevents "
                  "test-data leakage.")

        c1, c2, c3 = st.columns(3, gap="large")
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", f"{df.shape[1]:,}")
        c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
        st.write("")

        types_col, techniques_col = st.columns([5, 7], gap="large")
        with types_col:
            type_preview_card(df)
        with techniques_col:
            op = technique_picker(ops)

        if op["id"] == "type_correction":
            parameters_card(op, df)
        else:
            parameters_col, preview_col = st.columns([5, 7], gap="large")
            with parameters_col:
                params = parameters_card(op, df)
            with preview_col:
                preview_card(op, df, params)

    history_section()


def type_parameters_card(df: pd.DataFrame) -> None:
    explore = safe.real_module("modules.explore")
    if explore is None:
        ui.banner("error", "Type correction unavailable",
                  "The module modules.explore could not be loaded.")
        return
    with ui.card("params", "active"):
        ui.card_title("Type correction",
                      "Accept a detected suggestion or choose a type manually. Nothing changes until Apply.",
                      "sliders", ui.badge("Data types", "violet"))
        st.write("")
        try:
            changes = explore.type_correction_panel(df, key="prep_types")
        except Exception as exc:
            ui.banner("error", "Type correction unavailable",
                      "modules/explore.py raised an error for this dataset.")
            with st.expander("Technical details"):
                st.caption(f"{type(exc).__name__}: {exc}")
            return
        if changes:
            try:
                new_df = explore.apply_type_changes(df, changes)
            except ValueError as exc:
                ui.banner("error", "Conversion failed", str(exc))
            else:
                target_type = ", ".join(dict.fromkeys(changes.values()))
                state.push_deterministic(new_df, {
                    "op_id": "type_correction", "label": "Type correction",
                    "params": {"columns": list(changes), "to": target_type,
                               "changes": dict(changes)},
                    "summary": ui.summarize_diff(df, new_df),
                })
                state.flash("success", f"Converted {', '.join(changes)} to {target_type}.")
                st.rerun()


def type_preview_card(df: pd.DataFrame) -> None:
    with ui.card("type-preview"):
        ui.card_title("Current column types",
                      "This is the current dataset state. Choose conversions in the left panel.",
                      "columns")
        st.write("")
        types = pd.DataFrame({"Column": [str(c) for c in df.columns],
                              "Type": [str(t) for t in df.dtypes],
                              "Missing": [int(n) for n in df.isna().sum()]})
        ui.styled_dataframe(types, key="prep-dtypes", height=min(38 + 35 * len(types), 390))


def advisor(op: dict, df: pd.DataFrame) -> None:
    fn = op.get("advisor")
    if fn is None:
        return
    ok, info = safe.call(fn, df, error_title="Suggestions unavailable")
    if not ok or not info:
        return
    with st.expander(info.get("title", "Analysis"), expanded=True):
        if info.get("message"):
            st.caption(info["message"])
        table = info.get("table")
        if table is not None and len(table):
            ui.styled_dataframe(table, key=f"prep-adv-{op['id']}",
                                height=min(38 + 35 * len(table), 260))
        for param, values in (info.get("select") or {}).items():
            st.button(info.get("select_label", "Select suggestions"), icon=":material/checklist:",
                      key=f"prep-sel-{op['id']}-{param}", on_click=select_values,
                      args=(f"prep-{op['id']}-{param}", list(values)))
    st.write("")


def select_values(widget_key: str, values: list) -> None:
    st.session_state[widget_key] = values


def warnings(op: dict, df: pd.DataFrame, params: dict) -> None:
    fn = op.get("warn")
    if fn is None:
        return
    try:
        messages = fn(df, **params)
    except Exception:
        return
    for message in messages or []:
        ui.banner("warning", message)


def technique_picker(registry: list[dict]) -> dict:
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


def parameters_card(op: dict, df: pd.DataFrame) -> dict:
    if op["id"] == "type_correction":
        type_parameters_card(df)
        return {}
    with ui.card("params", "active"):
        ui.card_title(op["label"], op["description"], "sliders", ui.badge(op["category"], "violet"))
        st.write("")
        advisor(op, df)
        if op["params"]:
            params = ui.render_params(op["params"], key_prefix=f"prep-{op['id']}", df=df)
        else:
            params = {}
            st.caption("This technique has no parameters.")
        st.write("")
        if st.button(f"Apply {op['label'].lower()}", type="primary", icon=":material/check:",
                     width="stretch", key="prep-apply"):
            _apply(op, df, params)
    return params


def _apply(op: dict, df: pd.DataFrame, params: dict) -> None:
    if prep.is_statistical(op["id"], params):
        record = {"op_id": op["id"], "label": op["label"], "params": params}
        try:
            preview_df = op["apply"](df.copy(), **params)
        except ValueError as exc:
            ui.banner("error", f"Could not record {op['label'].lower()}", str(exc))
            return
        except Exception as exc:
            ui.banner("error", f"Could not record {op['label'].lower()}",
                      "An unexpected error occurred.")
            with st.expander("Technical details"):
                st.caption(f"{type(exc).__name__}: {exc}")
            return
        if not isinstance(preview_df, pd.DataFrame):
            ui.banner("error", f"Could not record {op['label'].lower()}",
                      "The technique did not return a table.")
            return
        record["summary"] = ui.summarize_diff(df, preview_df)
        state.push_statistical(record)
        state.flash("success", f"{op['label']} recorded. It will be fitted on the training "
                               "set when you train a model.")
        st.rerun()
        return

    with st.spinner("Applying..."):
        ok, new_df = safe.call(op["apply"], df.copy(), **params,
                               error_title=f"Could not apply {op['label'].lower()}")
    if ok and not isinstance(new_df, pd.DataFrame):
        ui.banner("error", f"Could not apply {op['label'].lower()}",
                  "The technique did not return a table (see INTEGRATION_GUIDE.md).")
    elif ok:
        state.push_deterministic(new_df, {
            "op_id": op["id"], "label": op["label"], "params": params,
            "summary": ui.summarize_diff(df, new_df),
        })
        state.flash("success", f"{op['label']} applied.")
        st.rerun()


def preview_card(op: dict, df: pd.DataFrame, params: dict) -> None:
    if op["id"] == "type_correction":
        return
    statistical = prep.is_statistical(op["id"], params)
    with ui.card("preview"):
        ui.card_title("Before / after preview",
                      "What applying the current settings would change.",
                      "compass",
                      ui.badge("After split" if statistical else "Live preview",
                               "violet" if statistical else "soft"))
        st.write("")
        ok, after = safe.call(op["apply"], df.copy(), **params,
                              error_title="Adjust the parameters to see a preview")
        if not ok:
            return
        if not isinstance(after, pd.DataFrame):
            ui.banner("error", "Preview unavailable", "The technique did not return a table.")
            return

        warnings(op, df, params)
        summary = ui.summarize_diff(df, after)
        ui.diff_summary(summary)
        st.caption("Preview on the full dataset. During training, these parameters are "
                   "learned on the training split only.")
        st.write("")
        t_after, t_before = st.tabs([":material/auto_awesome: After", ":material/history: Before"])
        rows = rows_to_show(df, after)
        with t_after:
            ui.styled_dataframe(highlight(df, after, rows), key="prep-after", height=390)
            st.caption("Changed cells are highlighted and listed above. Rows that change are shown first.")
        with t_before:
            before_rows = [r for r in rows if r in df.index] or list(df.index[:10])
            ui.styled_dataframe(df.loc[before_rows].style.format(precision=3), key="prep-before",
                                height=390)


def rows_to_show(before: pd.DataFrame, after: pd.DataFrame, n: int = 10) -> list:
    common_cols = [c for c in after.columns if c in before.columns]
    same_index = after.index.equals(before.index)
    if not same_index or not common_cols:
        return list(after.index[:n])
    b, a = before[common_cols], after[common_cols]
    changed = ~((a == b) | (a.isna() & b.isna())).all(axis=1)
    if len(after.columns) != len(common_cols):
        return list(after.index[:n])
    first = list(after.index[changed])[:n]
    rest = [i for i in after.index if i not in set(first)][: n - len(first)]
    return first + rest


def highlight(before: pd.DataFrame, after: pd.DataFrame, rows: list):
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


def history_section() -> None:
    history = st.session_state.history
    ui.section_title("History", "Deterministic operations are applied now; statistical "
                     "operations are fitted after the train/test split, in the order you list "
                     "them. The original import is never modified.", overline="Timeline")
    c1, c2 = st.columns([3, 1], gap="large")
    with c1, ui.card("history"):
        if history:
            ui.timeline(_with_tags(history))
        else:
            ui._html('<p style="color:var(--q-steel);margin:0">No operation applied yet. '
                     "The dataset is identical to the imported file.</p>")
    with c2:
        st.button("Undo last", icon=":material/undo:", width="stretch", key="prep-undo",
                  disabled=not history, on_click=undo)
        with st.popover("Reset all", icon=":material/restart_alt:", width="stretch",
                        disabled=not history):
            st.markdown("**Reset to the imported data?**")
            st.caption(f"This removes all {len(history)} operation(s). Trained models are cleared too.")
            st.button("Yes, reset", type="primary", key="prep-reset", on_click=reset,
                      width="stretch")
        st.write("")
        st.button("Continue to Modeling", type="primary", icon=":material/arrow_forward:",
                  width="stretch", key="prep-next", on_click=state.go_to, args=("modeling",))


def _with_tags(history: list[dict]) -> list[dict]:
    post_ats = {rec.get("at") for rec in st.session_state.prep_recipe_post}
    tagged = []
    for rec in history:
        tag = "after split" if rec.get("at") in post_ats else "applied now"
        tagged.append({**rec, "label": f"{rec['label']} · {tag}"})
    return tagged


def undo() -> None:
    label = st.session_state.history[-1]["label"] if st.session_state.history else ""
    state.undo_operation()
    state.flash("info", f"Undid: {label}.")


def reset() -> None:
    state.reset_processing()
    state.flash("info", "All operations removed. Back to the imported data.")