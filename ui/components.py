"""
ui/components.py - reusable UI building blocks and the Plotly theme.

Views compose pages ONLY from these helpers plus plain Streamlit widgets,
which keeps the look consistent and the views short.

Markup notes
------------
* HTML is injected with st.markdown(..., unsafe_allow_html=True). `_html()`
  collapses it to one line first: Markdown would otherwise turn indented
  lines into code blocks.
* Every dynamic string goes through `esc()` (html.escape) before it is put
  into markup, because dataset values and file names are user input.
* Containers that must look like cards use st.container(key="card-...");
  Streamlit adds the CSS class "st-key-card-..." which styles.css targets.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

import state

# ---------------------------------------------------------------------------
# Brand (change the name here only)
# ---------------------------------------------------------------------------
APP_NAME = "Quarry"
APP_TAGLINE = "Data mining studio"

# ---------------------------------------------------------------------------
# Palette tokens (mirror of the CSS variables in assets/styles.css)
# ---------------------------------------------------------------------------
CARBON = "#101114"
MIST = "#EEF0F2"
ELECTRIC = "#2547E8"
VIOLET = "#5F31C4"
LIME = "#C6F04A"
STEEL = "#55606D"
WHITE = "#FFFFFF"
CHART_SEQUENCE = [ELECTRIC, VIOLET, LIME, STEEL]

_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"


def esc(value: Any) -> str:
    """HTML-escape any value for safe interpolation into markup."""
    return html.escape(str(value), quote=True)


def _html(markup: str) -> None:
    """Render raw HTML (collapsed to a single line, see module docstring)."""
    flat = "".join(line.strip() for line in markup.splitlines())
    st.markdown(flat, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Icons - a tiny inline SVG set (Lucide-style, 24px grid, currentColor stroke)
# Inline SVG keeps icons crisp, themeable via CSS colour, and dependency-free.
# ---------------------------------------------------------------------------
_ICON_PATHS: dict[str, str] = {
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "x": '<path d="M18 6 6 18M6 6l12 12"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "rows": '<path d="M3 6h18M3 12h18M3 18h18"/>',
    "columns": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18M15 3v18"/>',
    "droplet": '<path d="M12 2.7 17.7 8.3a8 8 0 1 1-11.3 0z"/>',
    "copy": '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5M12 3v12"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/><path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "spark": '<path d="M12 3l1.9 5.8L20 10.7l-6.1 1.9L12 18.5l-1.9-5.9L4 10.7l6.1-1.9z"/>',
    "gauge": '<path d="M12 14l4-4"/><path d="M3.3 19a10 10 0 1 1 17.4 0"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "wand": '<path d="m15 4-11 11 5 5 11-11z"/><path d="M14 5l5 5M20 2v4M22 4h-4"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 16v-5M12 16V8M17 16v-9"/>',
    "tree": '<rect x="9" y="2" width="6" height="5" rx="1"/><rect x="2" y="17" width="6" height="5" rx="1"/><rect x="16" y="17" width="6" height="5" rx="1"/><path d="M12 7v5M5 17v-3h14v3"/>',
    "compass": '<circle cx="12" cy="12" r="10"/><path d="m16.2 7.8-2.1 6.3-6.3 2.1 2.1-6.3z"/>',
    "code": '<path d="m16 18 6-6-6-6M8 6l-6 6 6 6"/>',
    "history": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/>',
}


def icon(name: str, size: int = 18) -> str:
    """Return inline SVG markup for `name` (decorative: aria-hidden)."""
    body = _ICON_PATHS.get(name, _ICON_PATHS["info"])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
            'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>')


def logo_svg(size: int = 34) -> str:
    """Geometric mark: a cut gem (quarry -> mined value). Decorative."""
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 34 34" aria-hidden="true">'
            f'<rect width="34" height="34" rx="9" fill="{MIST}"/>'
            f'<path d="M17 6 27 14 17 28 7 14z" fill="{ELECTRIC}"/>'
            f'<path d="M17 6 27 14H7z" fill="{LIME}"/>'
            f'<path d="M17 14 27 14 17 28z" fill="{VIOLET}"/>'
            f'<path d="M17 6 27 14 17 28 7 14z" fill="none" stroke="{CARBON}" stroke-width="1.4" stroke-linejoin="round"/>'
            '</svg>')


# ---------------------------------------------------------------------------
# Global styling
# ---------------------------------------------------------------------------

def inject_css() -> None:
    """Inject assets/styles.css. Call once at the top of every run."""
    try:
        css = _CSS_PATH.read_text(encoding="utf-8")
    except OSError:
        css = ""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Text-level components
# ---------------------------------------------------------------------------

def badge(text: str, variant: str = "soft", icon_name: str | None = None) -> str:
    """Pill badge markup. variant: electric | violet | lime | carbon | soft | outline."""
    ico = icon(icon_name, 12) if icon_name else ""
    return f'<span class="q-badge q-badge--{variant}">{ico}{esc(text)}</span>'


def step_badge(num: int) -> str:
    """"STEP 03" pill used in page headers."""
    return badge(f"Step {num:02d}", "violet")


def page_header(step_id: str, title: str, subtitle: str = "") -> None:
    """Big page title with the step pill and position in the workflow."""
    info = state.step_info(step_id)
    _html(f"""
        <header class="q-page-header">
          <div class="q-page-header__meta">
            {step_badge(info['num'])}
            <span class="q-page-header__crumb">{esc(info['label'])} &middot; {info['num']} of {len(state.STEPS)}</span>
          </div>
          <h1>{esc(title)}</h1>
          {f'<p>{esc(subtitle)}</p>' if subtitle else ''}
        </header>
    """)


def section_title(title: str, caption: str = "", overline: str = "") -> None:
    """Section heading with optional overline and caption."""
    over = f'<p class="q-overline">{esc(overline)}</p>' if overline else ""
    cap = f"<p>{esc(caption)}</p>" if caption else ""
    _html(f'<div class="q-section">{over}<h2>{esc(title)}</h2>{cap}</div>')


def card_title(title: str, subtitle: str = "", icon_name: str = "layers",
               right_html: str = "") -> None:
    """Title row for a card container (icon tile + title + optional badge)."""
    sub = f"<p>{esc(subtitle)}</p>" if subtitle else ""
    right = f'<div class="q-card-title__right">{right_html}</div>' if right_html else ""
    _html(f"""
        <div class="q-card-title">
          <div class="q-card-title__icon">{icon(icon_name)}</div>
          <div><h3>{esc(title)}</h3>{sub}</div>{right}
        </div>
    """)


def card(key: str, variant: str = "") -> Any:
    """A card container: `with card("upload"): ...`.

    variant: "" | "active" (Electric ring) | "done" (Carbon border).
    The key becomes the CSS class st-key-card[-variant]-<key>.
    """
    prefix = f"card-{variant}-" if variant else "card-"
    return st.container(key=f"{prefix}{key}")


def html_card(inner_html: str) -> None:
    """Static card with arbitrary inner markup (caller escapes content)."""
    _html(f'<div class="q-card">{inner_html}</div>')


def key_values(pairs: Iterable[tuple[str, Any]]) -> str:
    """Definition-list markup for label/value pairs."""
    items = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in pairs)
    return f'<dl class="q-kv">{items}</dl>'


# ---------------------------------------------------------------------------
# Metric cards
# ---------------------------------------------------------------------------

def metric_card(label: str, value: Any, foot: str = "", icon_name: str = "chart",
                accent: str = "electric", foot_badge: str = "") -> str:
    """Return KPI card markup. accent: electric | violet | lime | steel."""
    fb = foot_badge or ""
    return (f'<div class="q-metric q-metric--{accent}" role="group" aria-label="{esc(label)}">'
            f'<div class="q-metric__top">{icon(icon_name)}<span class="q-overline">{esc(label)}</span></div>'
            f'<div class="q-metric__value">{esc(value)}</div>'
            f'<div class="q-metric__foot">{esc(foot)}{fb}</div></div>')


def metric_row(cards: list[str]) -> None:
    """Lay metric_card() markups out in equal columns."""
    for col, markup in zip(st.columns(len(cards)), cards):
        with col:
            _html(markup)


# ---------------------------------------------------------------------------
# Feedback: banners, empty states, guards, safe execution
# ---------------------------------------------------------------------------
_BANNER = {
    "info": ("info", "Info"),
    "success": ("check", "Success"),
    "warning": ("alert", "Warning"),
    "error": ("x", "Error"),
}


def banner(kind: str, title: str, message: str = "") -> None:
    """Styled message. kind: info | success | warning | error.

    Each kind has its own icon AND a text label, so meaning never depends on
    colour alone. role="alert" for errors/warnings so screen readers announce.
    """
    ico, label = _BANNER.get(kind, _BANNER["info"])
    role = "alert" if kind in ("error", "warning") else "status"
    text = f'<p class="q-banner__text">{esc(message)}</p>' if message else ""
    _html(f"""
        <div class="q-banner q-banner--{kind}" role="{role}">
          <div class="q-banner__icon">{icon(ico)}</div>
          <div><div class="q-banner__label">{label}</div>
          <p class="q-banner__title">{esc(title)}</p>{text}</div>
        </div>
    """)


def empty_state(title: str, message: str, icon_name: str = "database",
                action_label: str | None = None, action_step: str | None = None,
                key: str = "empty") -> None:
    """Friendly placeholder with an optional call to action that navigates."""
    _html(f"""
        <div class="q-empty">
          <div class="q-empty__icon">{icon(icon_name)}</div>
          <h3>{esc(title)}</h3><p>{esc(message)}</p>
        </div>
    """)
    if action_label and action_step:
        st.write("")
        _, mid, _ = st.columns([1, 1, 1])
        with mid:
            st.button(action_label, key=f"{key}-cta", type="primary", width="stretch",
                      on_click=state.go_to, args=(action_step,),
                      icon=":material/arrow_forward:")


_GUARD_COPY = {
    "data": ("No dataset yet", "This step needs data. Import a file or load the sample dataset first.",
             "Go to Import", "import", "upload"),
    "models": ("No trained model yet", "Train at least one classifier on the Modeling step to see results here.",
               "Go to Modeling", "modeling", "cpu"),
}


def require(step_id: str) -> bool:
    """Prerequisite guard. Renders an empty state pointing to the missing
    step and returns False when `step_id` is locked; returns True otherwise."""
    if state.is_unlocked(step_id):
        return True
    req = state.step_info(step_id)["requires"]
    title, msg, cta, target, ico = _GUARD_COPY[req]
    empty_state(title, msg, ico, cta, target, key=f"guard-{step_id}")
    return False


def pending_card(owner_file: str, function: str, detail: str = "",
                 is_registry: bool = False, body: str | None = None) -> None:
    """"Not implemented yet" placeholder naming the modules/ file it waits for.

    Shown by ui.safe when a stub function raises NotImplementedError or a
    stub registry is still empty. Uses an icon + text label, not colour.
    """
    if body is not None:
        body = esc(body)
    elif is_registry:
        body = (f"<code>{esc(function)}</code> is still empty. Entries registered there "
                "appear here automatically.")
    else:
        body = (f"<code>{esc(function)}()</code> is not implemented yet. This area fills in "
                "automatically as soon as it returns data.")
    todo = f'<p class="q-pending__todo">{esc(detail)}</p>' if detail else ""
    _html(f"""
        <div class="q-pending" role="status">
          <div class="q-pending__icon">{icon('code')}</div>
          <div class="q-pending__body">
            {badge('Not implemented yet', 'outline', 'clock')}
            <h3>Waiting for {esc(owner_file)}</h3>
            <p>{body}</p>{todo}
          </div>
        </div>
    """)


def show_flash() -> None:
    """Display toasts queued with state.flash() before the last rerun."""
    icons = {"success": ":material/check_circle:", "info": ":material/info:",
             "warning": ":material/warning:", "error": ":material/error:"}
    for kind, message in state.pop_flash():
        st.toast(message, icon=icons.get(kind, ":material/info:"))


# ---------------------------------------------------------------------------
# Data display
# ---------------------------------------------------------------------------

def styled_dataframe(df: pd.DataFrame, key: str, height: int | None = None,
                     column_config: dict | None = None, hide_index: bool = True) -> None:
    """st.dataframe inside a keyed wrapper (bordered, rounded, full width)."""
    with st.container(key=f"q-df-{key}"):
        kwargs: dict[str, Any] = {"hide_index": hide_index, "width": "stretch",
                                  "column_config": column_config}
        if height:
            kwargs["height"] = height
        st.dataframe(df, **kwargs)


def html_table(df: pd.DataFrame, highlight_index: int | None = None,
               highlight_badge: str = "Best", number_format: str = "{:.3f}") -> None:
    """Render a small table as styled HTML (used for model comparison, where
    a row needs a Lime "BEST" badge, which st.dataframe cannot hold)."""
    heads = "".join(
        f'<th class="{"num" if pd.api.types.is_numeric_dtype(df[c]) else ""}">{esc(c)}</th>'
        for c in df.columns)
    rows = []
    for i, (_, row) in enumerate(df.iterrows()):
        cells = []
        for j, col in enumerate(df.columns):
            val = row[col]
            is_num = pd.api.types.is_numeric_dtype(df[col])
            text = esc(number_format.format(val) if is_num else val)
            if j == 0 and i == highlight_index:
                text += " " + badge(highlight_badge, "lime", "spark")
            cells.append(f'<td class="{"num" if is_num else ""}">{text}</td>')
        cls = ' class="is-best"' if i == highlight_index else ""
        rows.append(f"<tr{cls}>{''.join(cells)}</tr>")
    _html(f'<table class="q-table"><thead><tr>{heads}</tr></thead><tbody>{"".join(rows)}</tbody></table>')


def timeline(history: list[dict[str, Any]]) -> None:
    """Vertical timeline of applied preprocessing operations (newest last)."""
    items = []
    for i, rec in enumerate(history, start=1):
        latest = " is-latest" if i == len(history) else ""
        params = ", ".join(f"{k}: {_fmt_param(v)}" for k, v in rec.get("params", {}).items())
        s = rec.get("summary", {})
        change = (f"{s.get('rows_before')}&rarr;{s.get('rows_after')} rows &middot; "
                  f"{s.get('cols_before')}&rarr;{s.get('cols_after')} cols &middot; "
                  f"{s.get('missing_before')}&rarr;{s.get('missing_after')} missing")
        tag = badge("Latest", "lime", "check") if latest else ""
        items.append(f"""
            <li class="{latest.strip()}">
              <span class="q-timeline__dot" aria-hidden="true">{i:02d}</span>
              <div class="q-timeline__title">{esc(rec['label'])} {tag}</div>
              <div class="q-timeline__meta">{esc(params) or 'Default parameters'}</div>
              <div class="q-timeline__meta">{change} &middot; {esc(rec.get('at', ''))}</div>
            </li>""")
    _html(f'<ol class="q-timeline" aria-label="Applied operations">{"".join(items)}</ol>')


def _fmt_param(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value)) if value else "all"
    return str(value)


def diff_summary(summary: dict[str, Any]) -> None:
    """Three before/after chips (rows, columns, missing) + changed columns."""
    def chip(label: str, before: int, after: int) -> str:
        delta = after - before
        if delta > 0:
            d = f'<span class="q-diff__delta q-diff__delta--up">&#9650; +{delta}</span>'
        elif delta < 0:
            d = f'<span class="q-diff__delta q-diff__delta--down">&#9660; {delta}</span>'
        else:
            d = '<span class="q-diff__delta q-diff__delta--same">no change</span>'
        return (f'<div class="q-diff__item"><div class="q-diff__label">{label}</div>'
                f'<div class="q-diff__value">{before} &rarr; {after}{d}</div></div>')

    s = summary
    lines = []
    if s["changed_columns"]:
        lines.append("<b>Modified:</b> " + esc(", ".join(s["changed_columns"])))
    if s["added_columns"]:
        lines.append("<b>Added:</b> " + esc(", ".join(s["added_columns"])))
    if s["removed_columns"]:
        lines.append("<b>Removed:</b> " + esc(", ".join(s["removed_columns"])))
    if not lines:
        lines.append("No column values change with these settings.")
    _html(f"""
        <div class="q-diff">
          {chip('Rows', s['rows_before'], s['rows_after'])}
          {chip('Columns', s['cols_before'], s['cols_after'])}
          {chip('Missing', s['missing_before'], s['missing_after'])}
        </div>
        <div class="q-cols">{'<br>'.join(lines)}</div>
    """)


# ---------------------------------------------------------------------------
# Column helpers (interface-side: they only decide which widget to draw)
# ---------------------------------------------------------------------------

def numeric_columns(df: pd.DataFrame) -> list[str]:
    """Numeric column names, in dataset order (-> number inputs, sliders)."""
    return [str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    """Non-numeric column names, in dataset order (-> selectboxes)."""
    return [str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def guess_target(df: pd.DataFrame) -> str | None:
    """Default selection for "class column" selectboxes: the last categorical
    column with <= 20 values, else the last column."""
    if df.shape[1] == 0:
        return None
    for col in reversed(categorical_columns(df)):
        if df[col].nunique(dropna=True) <= 20:
            return col
    return str(df.columns[-1])


def default_input_schema(df: pd.DataFrame, features: list[str]) -> list[dict[str, Any]]:
    """Prediction form used until modules/prediction.py input_schema() exists.

    Same format as input_schema(): a number field (median default, observed
    range) per numeric feature, a selectbox (most frequent default) otherwise.
    It only describes widgets; it computes no prediction.
    """
    fields: list[dict[str, Any]] = []
    for f in features:
        col = df[f]
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
            is_int = pd.api.types.is_integer_dtype(col)
            med = col.median()
            med = 0 if pd.isna(med) else med
            fields.append({"name": f, "kind": "numeric", "integer": bool(is_int),
                           "default": int(med) if is_int else round(float(med), 3),
                           "min": col.min(), "max": col.max(), "step": 1 if is_int else 0.1})
        else:
            values = col.dropna().astype(str)
            opts = sorted(values.unique().tolist()) or ["-"]
            mode = values.mode()
            fields.append({"name": f, "kind": "categorical", "options": opts,
                           "default": mode.iloc[0] if len(mode) else opts[0]})
    return fields


def summarize_diff(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, Any]:
    """What changed between two versions of the dataset (before/after panel
    and history timeline). Pure presentation helper, no data processing."""
    changed = []
    for col in [c for c in before.columns if c in after.columns]:
        b, a = before[col], after[col]
        if len(b) != len(a) or str(b.dtype) != str(a.dtype) or \
                not b.reset_index(drop=True).equals(a.reset_index(drop=True)):
            changed.append(str(col))
    return {
        "rows_before": int(before.shape[0]), "rows_after": int(after.shape[0]),
        "cols_before": int(before.shape[1]), "cols_after": int(after.shape[1]),
        "missing_before": int(before.isna().sum().sum()),
        "missing_after": int(after.isna().sum().sum()),
        "added_columns": [str(c) for c in after.columns if c not in before.columns],
        "removed_columns": [str(c) for c in before.columns if c not in after.columns],
        "changed_columns": changed,
    }


# ---------------------------------------------------------------------------
# Parameter widgets generated from a ParamSpec list (see modules/preprocessing.py)
# ---------------------------------------------------------------------------

def remembered(key: str, default: Any) -> Any:
    """Last value of widget `key`, surviving page switches.

    Streamlit deletes a widget's state when it is not rendered in a run (e.g.
    after navigating to another step). We mirror values under "_keep:<key>"
    and feed them back as the widget default when the widget is recreated.
    """
    return st.session_state.get(f"_keep:{key}", default)


def remember(key: str, value: Any) -> Any:
    st.session_state[f"_keep:{key}"] = value
    return value


def render_params(params: list[dict[str, Any]], key_prefix: str,
                  df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Render one widget per ParamSpec and return {name: value}.

    Dynamic options ("options_from") are resolved against `df`. Stale values
    (e.g. a column that was just dropped) are pruned before rendering, so
    Streamlit never receives a default that is not among the options.
    """
    values: dict[str, Any] = {}
    for spec in params:
        key = f"{key_prefix}-{spec['name']}"
        options = spec.get("options")
        source = spec.get("options_from")
        if source and df is not None:
            options = {"columns": [str(c) for c in df.columns],
                       "numeric_columns": numeric_columns(df),
                       "categorical_columns": categorical_columns(df)}[source]
        options = list(options or [])
        widget = spec["widget"]
        label, help_ = spec["label"], spec.get("help")
        default = spec.get("default")
        if widget == "multiselect" and default == "__all__":
            default = options
        default = remembered(key, default)

        if widget == "multiselect":
            if key in st.session_state:
                st.session_state[key] = [v for v in st.session_state[key] if v in options]
                value = st.multiselect(label, options, key=key, help=help_,
                                       placeholder="Choose columns")
            else:
                init = [v for v in (default or []) if v in options]
                value = st.multiselect(label, options, default=init, key=key, help=help_,
                                       placeholder="Choose columns")
        elif widget in ("selectbox", "radio"):
            if key in st.session_state and st.session_state[key] not in options:
                del st.session_state[key]
            idx = options.index(default) if default in options else 0
            if widget == "selectbox":
                value = st.selectbox(label, options, index=idx, key=key, help=help_)
            else:
                value = st.radio(label, options, index=idx, key=key, help=help_, horizontal=True)
        elif widget == "slider":
            # A value already in session state (e.g. set by a "Use best k"
            # button) must not be passed again as the default.
            init = None if key in st.session_state else default
            value = st.slider(label, spec["min"], spec["max"], init,
                              step=spec.get("step"), key=key, help=help_)
        elif widget == "number":
            value = st.number_input(label, spec.get("min"), spec.get("max"), default,
                                    step=spec.get("step"), key=key, help=help_)
        elif widget == "checkbox":
            value = st.toggle(label, value=bool(default), key=key, help=help_)
        else:
            raise ValueError(f"Unknown widget type '{widget}' in ParamSpec '{spec['name']}'")
        values[spec["name"]] = remember(key, value)
    return values


# ---------------------------------------------------------------------------
# Plotly theme
# ---------------------------------------------------------------------------
_GRID = "rgba(85, 96, 109, 0.16)"   # Steel tint

pio.templates["quarry"] = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=CARBON),
        title=dict(font=dict(size=16, color=CARBON), x=0, xanchor="left"),
        colorway=CHART_SEQUENCE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=40, b=8),
        xaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID, linecolor=_GRID,
                   tickfont=dict(color=STEEL), title=dict(font=dict(color=STEEL))),
        yaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID, linecolor=_GRID,
                   tickfont=dict(color=STEEL), title=dict(font=dict(color=STEEL))),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=CARBON), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=CARBON, font=dict(color=MIST, family="Inter"), bordercolor=CARBON),
        bargap=0.28,
        colorscale=dict(sequential=[[0, MIST], [0.5, VIOLET], [1, ELECTRIC]],
                        diverging=[[0, STEEL], [0.5, MIST], [1, ELECTRIC]]),
    ),
    data=dict(
        # Thin Carbon outline on bars: Lime marks reach >= 3:1 non-text
        # contrast against the light background (WCAG 1.4.11).
        bar=[go.Bar(marker=dict(line=dict(color=CARBON, width=1)))],
        histogram=[go.Histogram(marker=dict(line=dict(color=CARBON, width=1)))],
        box=[go.Box(marker=dict(color=ELECTRIC), line=dict(color=ELECTRIC))],
    ),
)
pio.templates.default = "plotly_white+quarry"

# Sequential scale for confusion matrices, diverging for correlations.
SEQUENTIAL_SCALE = [[0, WHITE], [0.35, "rgba(95, 49, 196, 0.45)"], [1, ELECTRIC]]
DIVERGING_SCALE = [[0, STEEL], [0.5, WHITE], [1, ELECTRIC]]


# ---------------------------------------------------------------------------
# Matplotlib / seaborn theme (for modules/explore.py, which we do not edit)
# ---------------------------------------------------------------------------

def apply_matplotlib_theme() -> None:
    """Give matplotlib/seaborn figures the app's identity via rcParams.

    Called before modules.explore.render_explore() on every run, so it also
    resets anything a previous chart changed (explore.py calls
    sns.set_palette() for its user-selectable "Palette" option; that choice
    then applies to the Charts section only, as its author intended).
    Inter is used when installed on the machine, otherwise the system
    sans-serif, without font-not-found warnings.
    """
    import matplotlib
    from cycler import cycler
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = ["Inter"] if "Inter" in installed else []
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": family + ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": CARBON,
        "axes.labelcolor": CARBON,
        "axes.titlecolor": CARBON,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 10,
        "axes.edgecolor": "#55606D50",          # Steel tint
        "axes.linewidth": 0.8,
        "axes.facecolor": WHITE,
        "axes.grid": False,                      # explore.py toggles grids itself
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=CHART_SEQUENCE),
        "grid.color": STEEL,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "xtick.color": STEEL,
        "ytick.color": STEEL,
        "xtick.labelcolor": CARBON,
        "ytick.labelcolor": CARBON,
        "legend.frameon": False,
        # Thin Carbon outline on bars / patches: Lime marks keep >= 3:1
        # contrast on the light background (WCAG 1.4.11).
        "patch.force_edgecolor": True,
        "patch.edgecolor": CARBON,
        "patch.linewidth": 0.6,
        "figure.facecolor": "none",              # transparent: sits on the card
        "figure.dpi": 110,
        "savefig.facecolor": WHITE,              # downloaded PNGs stay readable
        "savefig.bbox": "tight",
    })


def style_figure(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    """Apply the app template and common sizing to any Plotly figure."""
    fig.update_layout(template="plotly_white+quarry", height=height)
    if title:
        fig.update_layout(title_text=title)
    return fig


def plot(fig: go.Figure, key: str, height: int = 360) -> None:
    """Render a themed Plotly chart full-width with a minimal mode bar."""
    style_figure(fig, height)
    st.plotly_chart(fig, key=key, width="stretch", theme=None,
                    config={"displaylogo": False,
                            "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})
