"""Step 2 - Exploration.

The content is rendered by the teammate's REAL module, modules/explore.py
(render_explore), in both modes. This view only adds the page header, the
step badge, the card around it, and the app's matplotlib theme. explore.py
is never edited; its widgets are styled from assets/styles.css (selectors
under "modules/explore.py" there).
"""

from __future__ import annotations

import streamlit as st

import state
from ui import components as ui
from ui import safe


def render() -> None:
    ui.page_header("exploration", "Explore your dataset",
                   "Get a feel for the data before changing anything: size, gaps, types and distributions.")
    if not ui.require("exploration"):
        return

    n_ops = len(st.session_state.history)
    if n_ops:
        ui.banner("info", f"Showing the preprocessed dataset ({n_ops} operation{'s' * (n_ops > 1)} applied).",
                  "Reset the operations on the Preprocessing step to explore the original file.")

    explore = safe.real_module("modules.explore")
    if explore is None:
        return

    ui.apply_matplotlib_theme()
    with ui.card("explore"):
        try:
            explore.render_explore(state.working_df(), target=st.session_state.target, key="exp")
        except Exception as exc:  # noqa: BLE001 - never show a traceback
            ui.banner("error", "This section could not be displayed",
                      "modules/explore.py raised an error for this dataset. Try another section "
                      "or tell its owner.")
            with st.expander("Technical details"):
                st.caption(f"{type(exc).__name__}: {exc}")
