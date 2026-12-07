"""Step 1 - Import: upload a CSV / Excel / ARFF file or load a sample.

Uses the teammate's REAL loader, modules/data_loader.py, in both modes:
    load_data(file) -> validated DataFrame, raises DataLoadingError(message)
    SUPPORTED_FORMATS, MAX_FILE_SIZE -> drive the badges, hints and uploader filter.
Sample files are read from the repository's data/ folder with the same loader.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import state
from ui import components as ui
from ui import demo_data, safe

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def render() -> None:
    ui.page_header("import", "Bring in your data",
                   "Upload a CSV, Excel or ARFF file, or start instantly with a sample dataset.")
    loader = safe.real_module("modules.data_loader")
    if loader is None:
        return

    formats = sorted(loader.SUPPORTED_FORMATS)                 # e.g. [".arff", ".csv", ...]
    max_mb = loader.MAX_FILE_SIZE // (1024 * 1024)

    left, right = st.columns([3, 2], gap="large")
    with left, ui.card("upload"):
        _upload_card(loader, formats, max_mb)
    with right, ui.card("sample"):
        _sample_card(loader, formats)

    _summary()


# --------------------------------------------------------------------------
def _load(loader, source, error_title: str):
    """Call the real loader. DataLoadingError -> its own message in a styled card."""
    try:
        return loader.load_data(source)
    except loader.DataLoadingError as exc:
        ui.banner("error", error_title, str(exc))
    except Exception as exc:  # noqa: BLE001 - never show a traceback
        ui.banner("error", error_title,
                  "The file could not be read. Check that it is a valid CSV, Excel or ARFF file.")
        with st.expander("Technical details"):
            st.caption(f"{type(exc).__name__}: {exc}")
    return None


def _upload_card(loader, formats: list[str], max_mb: int) -> None:
    s = st.session_state
    ui.card_title("Upload a file", "Drag and drop it below, or browse your computer.", "upload")
    ui._html(f'<div class="q-drop-hint"><span>Accepted</span>'
             f'{"".join(ui.badge(f.lstrip(".").upper(), "soft", "file") for f in formats)}'
             f'{ui.badge(f"Max {max_mb} MB", "outline")}</div>')
    uploaded = st.file_uploader("Dataset file", type=[f.lstrip(".") for f in formats],
                                key="uploader", label_visibility="collapsed")
    ui._html('<div class="q-drop-hint">'
             f'{ui.badge("Excel", "outline", "info")}<span>exactly one worksheet, and no formulas '
             '(replace them with their values)</span></div>')

    # Parse once per new file. A failed parse is retried on the next run, which
    # keeps its message on screen while the file stays selected.
    if uploaded is not None and uploaded.file_id != s.source_id:
        with st.spinner(f"Reading {uploaded.name}..."):
            df = _load(loader, uploaded, "We couldn't import this file")
        if df is not None:
            s.source_id = uploaded.file_id
            ext = Path(uploaded.name).suffix.lower()
            state.set_dataset(df, {"name": uploaded.name, "format": ext.lstrip(".").upper(),
                                   "size_kb": round(uploaded.size / 1024, 1), "source": "Upload"})
            state.flash("success", f"{uploaded.name} imported.")


def _sample_files(formats: list[str]) -> list[Path]:
    if not DATA_DIR.is_dir():
        return []
    return sorted(p for p in DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() in formats)


def _sample_card(loader, formats: list[str]) -> None:
    ui.card_title("No file at hand?", "Load one of the project's sample datasets.", "spark",
                  ui.badge("Samples", "violet"))
    st.write("")
    files = _sample_files(formats)
    if files:
        labels = {p.relative_to(DATA_DIR).as_posix(): p for p in files}
        choice = st.selectbox("Sample dataset", list(labels), key="sample-file",
                              help="Files found in the data/ folder of the repository.")
        with st.container(key="cta-lime-sample"):
            clicked = st.button("Use sample dataset", icon=":material/bolt:", width="stretch")
        if clicked:
            path = labels[choice]
            with st.spinner(f"Loading {choice}..."):
                df = _load(loader, path, "This sample could not be loaded")
            if df is not None:
                state.set_dataset(df, {"name": path.name, "format": path.suffix.lstrip(".").upper(),
                                       "size_kb": round(path.stat().st_size / 1024, 1), "source": "Sample"})
                state.flash("success", f"{path.name} loaded.")
    elif demo_data.DEMO_MODE:
        st.caption("No sample file in data/. Demo mode offers a fake dataset for the design preview.")
        with st.container(key="cta-lime-sample"):
            if st.button("Use demo dataset", icon=":material/bolt:", width="stretch"):
                df = demo_data.demo_dataset()
                state.set_dataset(df, {"name": "demo_dataset", "format": "DEMO",
                                       "size_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
                                       "source": "Demo"})
                state.flash("success", "Demo dataset loaded.")
    else:
        ui.banner("info", "No sample file found",
                  f"Add a {', '.join(formats)} file to the data/ folder to see it here.")


def _summary() -> None:
    s = st.session_state
    if s.raw_df is None:
        ui.section_title("What happens next", overline="Workflow")
        ui.metric_row([
            ui.metric_card("Explore", "02", "Profile columns, spot gaps", "compass", "electric"),
            ui.metric_card("Prepare", "03", "Clean, scale, encode", "wand", "violet"),
            ui.metric_card("Model", "04", "Train 4 classifiers", "cpu", "steel"),
            ui.metric_card("Predict", "06", "Classify new instances", "target", "lime"),
        ])
        return

    meta, df = s.dataset_meta, s.raw_df
    ui.section_title("Loaded dataset", overline="Summary")
    c1, c2 = st.columns([2, 1], gap="large")
    with c1, ui.card("summary", "done"):
        ui.card_title(meta["name"], f"{meta['format']} · {meta['source']}", "file",
                      ui.badge("Loaded", "lime", "check"))
        ui._html(ui.key_values([
            ("Rows", f"{df.shape[0]:,}"), ("Columns", df.shape[1]),
            ("Numeric / categorical", f"{len(ui.numeric_columns(df))} / {len(ui.categorical_columns(df))}"),
            ("File size", f"{meta['size_kb']} KB"), ("Loaded at", meta["loaded_at"]),
        ]))
        st.write("")
        ui.styled_dataframe(df.head(5), key="import-head")
    with c2, ui.card("next", "active"):
        ui.card_title("Next: explore", "See distributions, gaps and correlations.", "compass")
        st.write("")
        st.button("Continue to Exploration", type="primary", icon=":material/arrow_forward:",
                  width="stretch", on_click=state.go_to, args=("exploration",), key="to-explore")
        st.button("Skip to Preprocessing", width="stretch", key="to-prep",
                  on_click=state.go_to, args=("preprocessing",))
