"""
app.py - entry point.  Run with:  streamlit run app.py

Responsibilities: page config, CSS injection, session-state init, the custom
sidebar stepper, and routing to the selected view. All page content lives in
views/; all reusable UI lives in ui/; all logic lives in the teammates'
modules/ and is reached through ui/safe.py. This file never imports modules/.
"""

from __future__ import annotations

import streamlit as st

import state
from ui import components as ui
from ui import demo_data
from views import evaluation, exploration, import_data, modeling, prediction, preprocessing

st.set_page_config(
    page_title=f"{ui.APP_NAME} - {ui.APP_TAGLINE}",
    page_icon=":material/diamond:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Routing table: step id -> render function. The order lives in state.STEPS.
VIEWS = {
    "import": import_data.render,
    "exploration": exploration.render,
    "preprocessing": preprocessing.render,
    "modeling": modeling.render,
    "evaluation": evaluation.render,
    "prediction": prediction.render,
}

# Icons per stepper status (Material Symbols). Together with the NOW / DONE /
# LOCKED tags drawn in CSS, status is never conveyed by colour alone.
STATUS_ICON = {
    "current": ":material/arrow_forward:",
    "done": ":material/check_circle:",
    "todo": ":material/radio_button_unchecked:",
    "locked": ":material/lock:",
}


def render_sidebar() -> None:
    with st.sidebar:
        ui._html(f"""
            <div class="q-brand">{ui.logo_svg()}
              <div><div class="q-brand__name">{ui.esc(ui.APP_NAME)}</div>
              <div class="q-brand__tag">{ui.esc(ui.APP_TAGLINE)}</div></div>
            </div>
        """)

        ui._html('<p class="q-overline">Workflow</p>')
        with st.container(key="stepper"):
            for step in state.STEPS:
                status = state.step_status(step["id"])
                info = state.step_info(step["id"])
                with st.container(key=f"nav-{status}-{step['id']}"):
                    st.button(
                        f"{info['num']:02d}  {step['label']}",
                        key=f"navbtn-{step['id']}",
                        icon=STATUS_ICON[status],
                        disabled=status == "locked",
                        help=step["hint"] if status != "locked" else
                        "Complete the previous steps to unlock",
                        on_click=state.go_to, args=(step["id"],),
                        width="stretch",
                    )

        done = sum(state.is_done(s["id"]) for s in state.STEPS)
        pct = int(100 * done / len(state.STEPS))
        ui._html(f"""
            <div class="q-progress" role="progressbar" aria-valuemin="0" aria-valuemax="{len(state.STEPS)}"
                 aria-valuenow="{done}" aria-label="Workflow progress">
              <div class="q-progress__bar"><div class="q-progress__fill" style="width:{pct}%"></div></div>
              <div class="q-progress__text">{done} of {len(state.STEPS)} steps complete</div>
            </div>
        """)

        meta = st.session_state.dataset_meta
        if meta is not None:
            df = state.working_df()
            ui._html('<p class="q-overline" style="margin-top:24px">Active dataset</p>')
            ui._html(f"""
                <div class="q-mini">
                  <div class="q-mini__name">{ui.esc(meta['name'])}</div>
                  {ui.key_values([
                      ("Shape", f"{df.shape[0]} x {df.shape[1]}"),
                      ("Operations", len(st.session_state.history)),
                      ("Trained models", len(st.session_state.trained_models)),
                  ])}
                </div>
            """)
            st.button("Clear dataset", key="clear-dataset", icon=":material/close:",
                      width="stretch", on_click=_clear_dataset)

        mock = ui.badge("Demo mode", "lime", "alert") if demo_data.DEMO_MODE else ""
        ui._html(f'<div class="q-foot">{mock}<p style="margin-top:10px">'
                 f'University data mining project &middot; UI v1.0</p></div>')


def _clear_dataset() -> None:
    state.clear_dataset()
    state.go_to("import")
    state.flash("info", "Dataset cleared. Import a new one to start again.")


def main() -> None:
    state.init_state()
    ui.inject_css()

    step = st.session_state.step
    if step not in VIEWS:
        step = st.session_state.step = "import"
    if state.is_unlocked(step):
        state.mark_visited(step)
    VIEWS[step]()

    # The sidebar is drawn AFTER the view on purpose: if the view changed the
    # state (dataset loaded, model trained...), the stepper reflects it in the
    # same run. Streamlit places sidebar content independently of call order.
    render_sidebar()
    ui.show_flash()


main()
