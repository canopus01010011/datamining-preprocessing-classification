
import io
import math
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from pandas.api import types as pdt
import seaborn as sns
import streamlit as st

SECTIONS = [
    "Overview", "Data view", "Types & info", "Statistics",
    "Missing values", "Duplicates", "Charts", "Correlation",
    "Categories", "Target balance",
]
CHARTS = ["Histogram", "Box plot", "Bar chart", "Pie chart", "Scatter plot"]
NUMERIC_CHARTS = {"Histogram", "Box plot"}
CATEGORY_CHARTS = {"Bar chart", "Pie chart"}
PALETTES = ["deep", "muted", "pastel", "bright", "dark", "colorblind",
            "Set2", "tab10", "viridis", "coolwarm", "rocket", "mako"]

# Text values that usually mean "missing" but are not real NaN.
_PLACEHOLDERS = {"?", "-", "--", "na", "n/a", "nan", "null", "none", "missing",
                 "unknown", "undefined", "#n/a"}

def _k(key, name):
    return f"{key}_{name}"


def _fingerprint(df):
    """Changes whenever the data changes shape / types / missing count, so every
    widget key built from it resets (a stored value above a new max would crash)."""
    raw = repr((list(map(str, df.columns)), [str(t) for t in df.dtypes],
                len(df), int(df.isna().sum().sum())))
    return format(zlib.crc32(raw.encode("utf-8")), "x")


def _num_cols(df):
    return [c for c in df.columns
            if pdt.is_numeric_dtype(df[c]) and not pdt.is_bool_dtype(df[c])]


def _dt_cols(df):
    return [c for c in df.columns if pdt.is_datetime64_any_dtype(df[c])]


def _cat_cols(df):
    return [c for c in df.columns
            if pdt.is_bool_dtype(df[c])
            or not (pdt.is_numeric_dtype(df[c]) or pdt.is_datetime64_any_dtype(df[c]))]


def _as_float(s):
    """float64 series: pd.NA -> NaN, +-inf -> NaN (every chart can draw it)."""
    return (pd.to_numeric(s, errors="coerce").astype("float64")
            .replace([np.inf, -np.inf], np.nan))


def _clean(s):
    return _as_float(s).dropna()


def _floatify(frame, cols):
    out = frame.copy()
    for c in cols:
        out[c] = _as_float(out[c])
    return out


def _label(value):
    if value is None or (not isinstance(value, (bytes, np.bytes_)) and pd.isna(value)):
        return "(missing)"
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _arrow_safe(frame):
    """Streamlit serialises with Arrow, which rejects object columns mixing types."""
    out = frame.copy()
    for c in out.columns:
        s = out[c]
        if s.dtype == object and s.dropna().map(type).nunique() > 1:
            out[c] = s.astype(str).where(s.notna())
    return out


def _show_df(frame, **kwargs):
    st.dataframe(_arrow_safe(frame), **kwargs)


def _safe_sort(frame, col, ascending):
    try:
        return frame.sort_values(col, ascending=ascending, kind="stable")
    except TypeError:
        st.warning(f"`{col}` mixes types: it was sorted as text.")
        order = np.argsort(frame[col].astype(str).to_numpy(), kind="stable")
        return frame.iloc[order if ascending else order[::-1]]


def _single_fig(w, h):
    fig = Figure(figsize=(w, h))       
    return fig, fig.subplots()


def _grid(n, ncols, w, h):
    ncols = max(1, min(int(ncols), n))
    nrows = math.ceil(n / ncols)
    fig = Figure(figsize=(w * ncols, h * nrows))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, list(flat[:n])


def _rotate_x(ax, angle=45):
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(angle)
        lbl.set_ha("right")


def _show_fig(fig, key, name):
    """Render the figure once, show it and offer the same PNG for download."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    data = buf.getvalue()
    st.image(data)
    st.download_button("Download chart (PNG)", data, file_name=f"{name}.png",
                       mime="image/png", key=_k(key, f"dl_{name}"))
    plt.close(fig)     


def _download_df(df, label, file_name, key):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"),
                       file_name=file_name, mime="text/csv", key=key)


def _counts(series, top_n, group_other, include_na, order):
    """value_counts with top-N, optional 'Other' group, optional missing category."""
    vc = series.value_counts(dropna=not include_na)
    vc = vc[vc > 0]                                
    if vc.empty:
        return pd.Series(dtype="int64")
    labels = vc.index.astype(object).map(_label)
    vc = pd.Series(vc.to_numpy(), index=labels).groupby(level=0, sort=False).sum()
    vc = vc.sort_values(ascending=False, kind="stable")
    other = None
    if len(vc) > top_n:
        rest = int(vc.iloc[top_n:].sum())
        vc = vc.head(top_n)
        other = rest if group_other and rest > 0 else None
    if order == "Label":
        vc = vc.sort_index()
    elif order == "Count (asc)":
        vc = vc.sort_values(ascending=True, kind="stable")
    if other is not None:
        vc = pd.concat([vc, pd.Series({"Other": other})])
    return vc


def placeholder_report(df):
    """Text cells such as '-', 'NA', 'unknown' that are NOT real missing values."""
    rows = []
    for c in _cat_cols(df):
        s = df[c].dropna().astype(str).str.strip().str.lower()
        hits = s[s.isin(_PLACEHOLDERS)]
        if len(hits):
            rows.append({"column": str(c), "count": int(len(hits)),
                         "tokens": ", ".join(sorted(hits.unique())[:5])})
    return pd.DataFrame(rows, columns=["column", "count", "tokens"])



def render_explore(df, target=None, key="exp"):
    """Render the whole exploration phase for a DataFrame."""
    if df is None or len(df.columns) == 0:
        st.info("Import a dataset first.")
        return
    if len(df) == 0:
        st.info("The dataset has no rows.")
        return

    section = st.radio("Section", SECTIONS, horizontal=True, key=_k(key, "section"))
    st.divider()
    key = f"{key}_{_fingerprint(df)}"      
    pages = {
        "Overview": _overview,
        "Data view": _data_view,
        "Types & info": _types_info,
        "Statistics": _statistics,
        "Missing values": _missing,
        "Duplicates": _duplicates,
        "Charts": _charts,
        "Correlation": correlation,
        "Categories": categories,
        "Target balance": lambda d, k: target_balance(d, k, target),
    }
    pages[section](df, key)



def _overview(df, key):
    n_rows, n_cols = df.shape
    n_num, n_cat = len(_num_cols(df)), len(_cat_cols(df))
    n_dt = len(_dt_cols(df))
    miss = int(df.isna().sum().sum())
    dup = int(df.duplicated().sum())

    c = st.columns(4)
    c[0].metric("Rows", f"{n_rows:,}")
    c[1].metric("Columns", f"{n_cols:,}")
    c[2].metric("Numeric / Categorical / Date", f"{n_num} / {n_cat} / {n_dt}")
    c[3].metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    c = st.columns(4)
    c[0].metric("Missing cells", f"{miss:,}", f"{miss / max(df.size, 1) * 100:.2f}% of cells", delta_color="off")
    c[1].metric("Columns with missing", int((df.isna().sum() > 0).sum()))
    c[2].metric("Duplicate rows", f"{dup:,}", f"{dup / max(n_rows, 1) * 100:.2f}% of rows", delta_color="off")
    c[3].metric("Complete rows", f"{int((~df.isna().any(axis=1)).sum()):,}")

    st.subheader("Column types")
    counts = df.dtypes.astype(str).value_counts().rename_axis("dtype").reset_index(name="columns")
    st.dataframe(counts, hide_index=True)

    st.subheader("Automatic observations")
    with st.expander("Thresholds"):
        c = st.columns(3)
        skew_thr = c[0].number_input("Skewness above", 0.0, 10.0, 1.0, 0.1, key=_k(key, "obs_skew"))
        miss_thr = c[1].number_input("Missing % above", 0.0, 100.0, 30.0, 1.0, key=_k(key, "obs_miss"))
        card_thr = c[2].number_input("Categories above", 2, 10000, 50, key=_k(key, "obs_card"))
    obs = []
    for col in _num_cols(df):
        s = _clean(df[col])
        if len(s) > 2 and s.nunique() > 2:
            sk = s.skew()
            if abs(sk) > skew_thr:
                obs.append(f"`{col}` is skewed (skewness = {sk:.2f}): look at the histogram, "
                           "consider a transform or outlier handling.")
    for col in df.columns:
        if df[col].nunique(dropna=True) <= 1:
            obs.append(f"`{col}` is constant (at most one distinct value): it carries no "
                       "information, consider dropping it.")
        pct = df[col].isna().mean() * 100
        if pct > miss_thr:
            obs.append(f"`{col}` has {pct:.1f}% missing values: imputation may be unreliable, "
                       "consider dropping the column.")
    for col in _cat_cols(df):
        n_unique = df[col].nunique()
        if n_unique > card_thr:
            obs.append(f"`{col}` has {n_unique} categories: One-Hot encoding would create "
                       "too many columns.")
    ph = placeholder_report(df)
    for _, r in ph.iterrows():
        obs.append(f"`{r['column']}` contains {r['count']} placeholder text value(s) "
                   f"({r['tokens']}) that are not counted as missing.")
    if dup:
        obs.append(f"{dup} duplicate rows found: check the Duplicates section.")
    if obs:
        for o in obs:
            st.markdown(f"- {o}")
    else:
        st.success("Nothing suspicious detected with the current thresholds.")



def _data_view(df, key):
    row1, row2 = st.container(), st.container()

    with row2:
        c = st.columns([3, 2, 1, 1])
        cols = c[0].multiselect("Columns", df.columns.tolist(), default=df.columns.tolist(),
                                key=_k(key, "dv_cols"))
        sort_col = c[1].selectbox("Sort by", ["(none)"] + df.columns.tolist(), key=_k(key, "dv_sort"))
        asc = c[2].checkbox("Ascending", True, key=_k(key, "dv_asc"))
        only_na = c[3].checkbox("Only rows with missing", False, key=_k(key, "dv_na"))

    base = df[df.isna().any(axis=1)] if only_na else df     # filter BEFORE slicing
    total = len(base)
    if total == 0:
        row1.info("No row matches these filters.")
        return
    if not cols:
        row1.info("Select at least one column.")
        return

    with row1:
        c = st.columns([2, 1, 1])
        mode = c[0].radio("Rows to show", ["Head", "Tail", "Random sample", "Row range"],
                          horizontal=True, key=_k(key, "dv_mode"))
        if mode == "Row range":
            start = int(c[1].number_input("From row", 0, max(total - 1, 0), 0,
                                          key=_k(key, f"dv_start_{total}")))
            end = int(c[2].number_input("To row (excluded)", 1, total, min(10, total),
                                        key=_k(key, f"dv_end_{total}")))
            if end <= start:
                st.warning("'To row' must be greater than 'From row'.")
                return
            view = base.iloc[start:end]
        else:
            n = int(c[1].number_input("How many rows", 1, total, min(5, total),
                                      key=_k(key, f"dv_n_{total}")))
            if mode == "Head":
                view = base.head(n)
            elif mode == "Tail":
                view = base.tail(n)
            else:
                seed = int(c[2].number_input("Random seed", 0, 10_000, 42, key=_k(key, "dv_seed")))
                view = base.sample(min(n, total), random_state=seed)

    if sort_col != "(none)":
        view = _safe_sort(view, sort_col, asc)
    view = view[cols]
    st.caption(f"Showing {len(view):,} of {len(df):,} rows"
               f"{' (rows with missing values only)' if only_na else ''} and "
               f"{view.shape[1]} of {df.shape[1]} columns. Sorting applies to the rows shown.")
    _show_df(view)
    _download_df(view, "Download this view (CSV)", "view.csv", _k(key, "dv_dl"))


def _types_info(df, key):
    info = pd.DataFrame({
        "column": df.columns.astype(str),
        "dtype": df.dtypes.astype(str).values,
        "non-null": df.notna().sum().values,
        "null": df.isna().sum().values,
        "unique": df.nunique(dropna=True).values,
        "example": [df[c].dropna().iloc[0] if df[c].notna().any() else None for c in df.columns],
    })
    info["example"] = info["example"].astype(str)
    c = st.columns([2, 3])
    kinds = c[0].multiselect("Filter by dtype", sorted(info["dtype"].unique()), key=_k(key, "ti_kinds"))
    search = c[1].text_input("Search a column name", key=_k(key, "ti_search"))
    if kinds:
        info = info[info["dtype"].isin(kinds)]
    if search:
        info = info[info["column"].str.contains(search, case=False, na=False, regex=False)]
    st.dataframe(info, hide_index=True)

    with st.expander("df.info() output"):
        buf = io.StringIO()
        df.info(buf=buf)
        st.code(buf.getvalue())

    view = st.radio("Show dtype distribution as", ["Nothing", "Bar chart", "Pie chart"],
                    horizontal=True, key=_k(key, "ti_chart"))
    if view != "Nothing":
        vc = df.dtypes.astype(str).value_counts()
        fig, ax = _single_fig(5, 3.5)
        colors = sns.color_palette("deep", len(vc))
        if view == "Bar chart":
            ax.bar(vc.index, vc.values, color=colors)
            ax.set_ylabel("columns")
        else:
            ax.pie(vc.values, labels=vc.index, autopct="%1.0f%%", colors=colors)
        ax.set_title("Column types")
        _show_fig(fig, key, "dtypes")



_PROPOSAL_TYPES = {"float": "numeric", "integer": "integer",
                   "datetime": "datetime", "boolean": "boolean"}
_DATE_PATTERN = r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"
_QUOTES = r'^[\'"]+|[\'"]+$'
_LEADING_ZERO = r"^[+-]?0\d+$"


def _to_datetime(s):
    try:
        return pd.to_datetime(s, errors="coerce", format="mixed")
    except TypeError:                               # pandas < 2
        return pd.to_datetime(s, errors="coerce")


def _already_typed(s):
    return (pdt.is_numeric_dtype(s) or pdt.is_bool_dtype(s)
            or pdt.is_datetime64_any_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype))


def _nonempty_text(s):
    values = s.dropna().astype(str).str.strip()
    return values[values != ""]


def detect_type_issues(df, min_ratio=0.95):
    """Columns stored as text whose content is entirely numeric / boolean / date.
    Only conversions that will succeed with apply_type_changes are proposed."""
    rows = []
    for col in df.columns:
        s = df[col]
        if _already_typed(s):
            continue
        values = _nonempty_text(s)
        if values.empty:
            continue
        example, note, proposed = str(values.iloc[0]), "", None

        cleaned = values.str.replace(_QUOTES, "", regex=True).str.strip()
        numbers = pd.to_numeric(cleaned, errors="coerce")
        if np.isfinite(numbers).all():
            if cleaned.str.match(_LEADING_ZERO).any():
                continue                                  # identifier-like codes: keep as text
            whole = bool((numbers == numbers.round()).all() and numbers.abs().max() < 2 ** 53)
            has_missing = len(values) < len(s)
            proposed = "integer" if whole and not has_missing else "float"
            if whole and has_missing:
                note = "has missing values: float keeps imputation simple"
            if cleaned.nunique() <= 5 and len(values) >= 20:
                note = (note + "; " if note else "") + \
                    f"only {cleaned.nunique()} distinct values: may be a categorical code"
        else:
            lowered = values.str.lower()
            if set(lowered.unique()) <= {"true", "false"}:
                proposed = "boolean"
            elif values.str.match(_DATE_PATTERN).mean() >= min_ratio:
                sample = _to_datetime(values.head(1000))
                if sample.notna().mean() >= min_ratio and _to_datetime(values).notna().all():
                    proposed = "datetime"
                    note = "day/month order is guessed; classifiers cannot use dates directly"
        if proposed:
            rows.append({"Column": str(col), "Current type": str(s.dtype), "Proposed type": proposed,
                         "Non-convertible": 0, "Example": example, "Note": note})
    return pd.DataFrame(rows, columns=["Column", "Current type", "Proposed type",
                                       "Non-convertible", "Example", "Note"])


def near_numeric_report(df, min_ratio=0.9):
    """Text columns that are mostly numeric but hold a few values that block conversion."""
    rows = []
    for col in df.columns:
        s = df[col]
        if _already_typed(s):
            continue
        values = _nonempty_text(s)
        if values.empty:
            continue
        cleaned = values.str.replace(_QUOTES, "", regex=True).str.strip()
        ok = np.isfinite(pd.to_numeric(cleaned, errors="coerce"))
        if ok.all() or ok.mean() < min_ratio:
            continue
        bad = values[~ok]
        rows.append({"Column": str(col), "Numeric %": round(ok.mean() * 100, 1),
                     "Blocking values": int(len(bad)),
                     "Examples": ", ".join(map(str, bad.unique()[:5]))})
    return pd.DataFrame(rows, columns=["Column", "Numeric %", "Blocking values", "Examples"])


def type_correction_panel(df, key="exp_types"):
    """Returns {column: type} when the user applies a conversion, else None."""
    key = f"{key}_{_fingerprint(df)}"
    st.markdown("**Type correction**")
    proposals = detect_type_issues(df)
    if proposals.empty:
        st.caption("No obviously wrong column type detected. You can still convert columns by hand.")
    else:
        st.caption("Columns whose content suggests a different type. Tick the conversions you accept.")
        tick_all = st.toggle("Tick all suggestions", key=_k(key, "tick_all"))
        table = proposals.copy()
        table.insert(0, "Convert", bool(tick_all))
        signature = zlib.crc32(repr((tuple(proposals["Column"]), tuple(proposals["Proposed type"]))).encode())
        edited = st.data_editor(
            table, hide_index=True, key=_k(key, f"proposals_{signature}_{int(tick_all)}"),
            disabled=[c for c in table.columns if c != "Convert"],
            column_config={"Convert": st.column_config.CheckboxColumn("Convert", default=False)})
        accepted = edited[edited["Convert"]]
        if st.button(f"Apply {len(accepted)} selected conversion(s)", key=_k(key, "apply_prop"),
                     disabled=accepted.empty):
            changes = {r["Column"]: _PROPOSAL_TYPES[r["Proposed type"]] for _, r in accepted.iterrows()}
            try:
                apply_type_changes(df[list(changes)], changes)      # dry run: fail before committing
            except (ValueError, TypeError, OverflowError) as exc:
                st.error(str(exc))
                return None
            return changes

    near = near_numeric_report(df)
    if not near.empty:
        with st.expander("Almost numeric columns (a few values block the conversion)"):
            _show_df(near)
            st.caption("Fix or remove these values first, then the column will be proposed.")

    with st.expander("Manual conversion", expanded=proposals.empty):
        cols = st.multiselect("Columns to convert", df.columns.tolist(), key=_k(key, "cols"))
        new_type = st.selectbox("Convert to", ["numeric", "integer", "category", "text",
                                               "datetime", "boolean"], key=_k(key, "type"))
        if cols:
            changes = {c: new_type for c in cols}
            try:
                preview = apply_type_changes(df[cols], changes)
            except (ValueError, TypeError, OverflowError) as exc:
                st.error(str(exc))
                return None
            st.caption("Conversion is valid. New types: "
                       + ", ".join(f"{c}: {preview[c].dtype}" for c in cols))
            if st.button("Apply conversion", key=_k(key, "apply")):
                return changes
    return None


def _numeric_text(s):
    """Text -> cleaned text (quotes / spaces removed, blanks -> NaN) ready for to_numeric."""
    cleaned = (s.astype("string").str.strip()
               .str.replace(_QUOTES, "", regex=True).str.strip())
    blank = cleaned.isna() | cleaned.fillna("").eq("")
    return cleaned.astype(object).where(~blank, np.nan)


def apply_type_changes(df, changes):
    """Strict conversion: raises ValueError when a value cannot be converted."""
    out = df.copy()

    for col, t in changes.items():
        if col not in out.columns:
            raise ValueError(f"Unknown column '{col}'.")
        if t not in ("integer", "category", "text", "datetime", "boolean") and not t.startswith("numeric"):
            raise ValueError(f"Unknown type '{t}' for column '{col}'.")

        if t.startswith("numeric") or t == "integer":
            src = out[col]
            cleaned = _numeric_text(src)
            converted = pd.to_numeric(cleaned, errors="coerce").astype("float64")
            present = cleaned.notna()
            invalid = present & (converted.isna() | np.isinf(converted.fillna(0)))
            if invalid.any():
                examples = src.loc[invalid].head(10).tolist()
                raise ValueError(f"Cannot convert column '{col}' to numeric. "
                                 f"Invalid values: {examples}")

            if t == "integer":
                fractional = converted.notna() & (converted % 1 != 0)
                if fractional.any():
                    examples = src.loc[fractional].head(10).tolist()
                    raise ValueError(f"Column '{col}' contains decimal values: {examples}. "
                                     "Use Numeric instead.")
                if converted.abs().max() >= 2 ** 63:
                    raise ValueError(f"Column '{col}' contains values outside "
                                     "the supported Integer range.")
                out[col] = converted.astype("Int64") if converted.isna().any() \
                    else converted.astype("int64")
            else:
                out[col] = converted        # plain float64: safest for seaborn / sklearn

        elif t == "category":
            out[col] = out[col].astype("category")

        elif t == "text":
            out[col] = out[col].astype(str).where(out[col].notna())

        elif t == "datetime":
            src = out[col]
            parsed = _to_datetime(src)
            blank = src.astype("string").str.strip().eq("").fillna(False)
            bad = src.notna() & parsed.isna() & ~blank
            if bad.any():
                raise ValueError(f"Cannot convert column '{col}' to datetime. "
                                 f"Invalid values: {src.loc[bad].head(10).tolist()}")
            out[col] = parsed

        elif t == "boolean":
            src = out[col]
            if pdt.is_bool_dtype(src):
                out[col] = src.astype("boolean") if src.isna().any() else src.astype(bool)
                continue
            if pdt.is_numeric_dtype(src):
                mapped = src.map({0: False, 1: True})
                present = src.notna()
            else:
                lowered = src.astype("string").str.strip().str.casefold()
                lowered = lowered.mask(lowered.eq(""))
                mapped = lowered.map({"true": True, "false": False, "1": True, "0": False})
                present = lowered.notna()
            bad = present & mapped.isna()
            if bad.any():
                examples = ", ".join(repr(v) for v in src.loc[bad].head(5))
                more = " and other values" if bad.sum() > 5 else ""
                raise ValueError(f"Cannot convert column '{col}' to boolean. "
                                 f"Unsupported value(s): {examples}{more}. "
                                 "Use True, False, 1, 0, or missing values.")
            if mapped.isna().any():
                out[col] = pd.array([None if pd.isna(v) else bool(v) for v in mapped], dtype="boolean")
            else:
                out[col] = mapped.astype(bool)

    return out

def _statistics(df, key):
    kind = st.radio("Statistics", ["Numeric summary", "Five-number summary + IQR fences",
                                   "Categorical summary", "All columns (describe include='all')"],
                    horizontal=True, key=_k(key, "st_kind"))
    num, cat = _num_cols(df), _cat_cols(df)

    if kind == "Numeric summary":
        cols = st.multiselect("Columns", num, default=num, key=_k(key, "st_cols_num"))
        pct = st.multiselect("Percentiles", [1, 5, 10, 25, 50, 75, 90, 95, 99],
                             default=[25, 50, 75], key=_k(key, "st_pct"))
        c = st.columns(2)
        add_var = c[0].checkbox("Variance", False, key=_k(key, "st_var"))
        add_rng = c[1].checkbox("Range (max - min)", False, key=_k(key, "st_rng"))
        if cols:
            data = _floatify(df[cols], cols)
            d = data.describe(percentiles=[p / 100 for p in pct]).T
            if add_var:
                d["variance"] = data.var()
            if add_rng:
                d["range"] = d["max"] - d["min"]
            st.dataframe(d)
        else:
            st.info("No numeric column selected.")

    elif kind.startswith("Five-number"):
        cols = st.multiselect("Columns", num, default=num, key=_k(key, "st_cols_5"))
        c = st.columns(2)
        factor = c[0].number_input("IQR factor", 0.5, 5.0, 1.5, 0.1, key=_k(key, "st_factor"))
        skip_bin = c[1].checkbox("Skip binary (0/1) columns", True, key=_k(key, "st_skipbin"))
        rows = []
        for col in cols:
            s = _clean(df[col])
            if s.empty or (skip_bin and s.nunique() <= 2):
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - factor * iqr, q3 + factor * iqr
            rows.append({"column": col, "min": s.min(), "Q1": q1, "median": s.median(),
                         "Q3": q3, "max": s.max(), "IQR": iqr, "lower fence": lo,
                         "upper fence": hi, "outliers (IQR)": int(((s < lo) | (s > hi)).sum())})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Fences = Q1 - factor x IQR and Q3 + factor x IQR. A binary column has an IQR "
                   "of 0 or 1, so its outlier count is meaningless.")

    elif kind == "Categorical summary":
        cols = st.multiselect("Columns", cat, default=cat, key=_k(key, "st_cols_cat"))
        if cols:
            _show_df(df[cols].describe().T)
        else:
            st.info("No categorical column selected.")
    else:
        _show_df(df.describe(include="all").T)



def _missing(df, key):
    total_miss = int(df.isna().sum().sum())
    complete = int((~df.isna().any(axis=1)).sum())
    c = st.columns(3)
    c[0].metric("Missing cells", f"{total_miss:,}")
    c[1].metric("Rows with at least one missing", f"{len(df) - complete:,}")
    c[2].metric("Complete rows", f"{complete:,}")

    c = st.columns([3, 1, 1])
    cols = c[0].multiselect("Columns", df.columns.tolist(), default=df.columns.tolist(), key=_k(key, "ms_cols"))
    only = c[1].checkbox("Only with missing", True, key=_k(key, "ms_only"))
    thr = c[2].number_input("Min missing %", 0.0, 100.0, 0.0, 1.0, key=_k(key, "ms_thr"))

    tab = pd.DataFrame({
        "column": cols,
        "dtype": [str(df[c_].dtype) for c_ in cols],
        "missing": [int(df[c_].isna().sum()) for c_ in cols],
        "missing %": [round(df[c_].isna().mean() * 100, 2) for c_ in cols],
    }, columns=["column", "dtype", "missing", "missing %"])
    if only:
        tab = tab[tab["missing"] > 0]
    tab = tab[tab["missing %"] >= thr].sort_values("missing", ascending=False)
    st.dataframe(tab, hide_index=True)
    if tab.empty:
        st.success("No column matches (no missing values with these filters).")

    ph = placeholder_report(df)
    if not ph.empty:
        st.warning("Some text values look like missing values but are not counted above "
                   "(they are real strings).")
        st.dataframe(ph, hide_index=True)

    chart = st.radio("Chart", ["Nothing", "Bar chart", "Pie (one column)"],
                     horizontal=True, key=_k(key, "ms_chart"))
    if chart == "Bar chart" and not tab.empty:
        c = st.columns(3)
        horiz = c[0].checkbox("Horizontal", True, key=_k(key, "ms_h"))
        as_pct = c[1].checkbox("Show %", True, key=_k(key, "ms_pct"))
        color = c[2].selectbox("Palette", PALETTES, key=_k(key, "ms_pal"))
        vals = tab["missing %"] if as_pct else tab["missing"]
        fig, ax = _single_fig(*((7, max(3, 0.35 * len(tab))) if horiz else (max(6, 0.5 * len(tab)), 4)))
        pal = sns.color_palette(color, len(tab))
        if horiz:
            ax.barh(tab["column"].astype(str), vals, color=pal)
            ax.invert_yaxis()
            ax.set_xlabel("missing %" if as_pct else "missing values")
        else:
            ax.bar(tab["column"].astype(str), vals, color=pal)
            ax.set_ylabel("missing %" if as_pct else "missing values")
            _rotate_x(ax)
        ax.set_title("Missing values per column")
        _show_fig(fig, key, "missing_bar")
    elif chart == "Pie (one column)" and cols:
        col = st.selectbox("Column", cols, key=_k(key, "ms_piecol"))
        m = int(df[col].isna().sum())
        if m == 0 or m == len(df):
            st.info("Nothing to compare: the column is " + ("complete." if m == 0 else "entirely missing."))
        else:
            fig, ax = _single_fig(4, 4)
            ax.pie([m, len(df) - m], labels=["missing", "present"], autopct="%1.1f%%",
                   colors=["#d9534f", "#5bc0de"], startangle=90)
            ax.set_title(str(col))
            _show_fig(fig, key, "missing_pie")

    st.subheader("Inspect the rows of one column")
    with_na = [c_ for c_ in df.columns if df[c_].isna().any()]
    if with_na:
        c = st.columns([2, 1])
        col = c[0].selectbox("Column", with_na, key=_k(key, "ms_inspect"))
        n = c[1].number_input("Rows to show", 1, 1000, 10, key=_k(key, "ms_inspect_n"))
        _show_df(df[df[col].isna()].head(int(n)))
    else:
        st.caption("No column has missing values.")


def _duplicates(df, key):
    c = st.columns([3, 1])
    subset = c[0].multiselect("Columns used to decide a duplicate (empty = all columns)",
                              df.columns.tolist(), key=_k(key, "du_subset"))
    keep_label = c[1].radio("Keep", ["first", "last", "none (show all copies)"], key=_k(key, "du_keep"))
    keep = {"first": "first", "last": "last"}.get(keep_label, False)
    subset = subset or None

    mask = df.duplicated(subset=subset, keep=keep)
    n_dup = int(mask.sum())
    c = st.columns(3)
    c[0].metric("Duplicate rows", f"{n_dup:,}")
    c[1].metric("% of rows", f"{n_dup / max(len(df), 1) * 100:.2f}%")
    c[2].metric("Rows left after dropping", f"{len(df) - int(df.duplicated(subset=subset).sum()):,}")

    if n_dup == 0:
        st.success("No duplicate rows with these settings.")
        return
    c = st.columns(2)
    n = c[0].number_input("Rows to display", 1, max(n_dup, 1), min(20, n_dup),
                          key=_k(key, f"du_n_{n_dup}"))      # n_dup in the key: max changes with "Keep"
    sort_adjacent = c[1].checkbox("Put identical rows next to each other", True, key=_k(key, "du_sort"))
    dups = df[mask]
    if sort_adjacent:
        try:
            dups = dups.sort_values(subset or df.columns.tolist(), kind="stable")
        except TypeError:
            st.caption("Rows could not be grouped (a column mixes types).")
    _show_df(dups.head(int(n)))
    _download_df(dups, "Download duplicate rows (CSV)", "duplicates.csv", _k(key, "du_dl"))

    chart = st.radio("Chart", ["Nothing", "Bar chart", "Pie chart"], horizontal=True, key=_k(key, "du_chart"))
    if chart != "Nothing":
        vals = [len(df) - n_dup, n_dup]
        fig, ax = _single_fig(4.5, 3.5)
        if chart == "Pie chart":
            ax.pie(vals, labels=["unique", "duplicate"], autopct="%1.1f%%", colors=["#5bc0de", "#d9534f"])
        else:
            ax.bar(["unique", "duplicate"], vals, color=["#5bc0de", "#d9534f"])
            ax.set_ylabel("rows")
        _show_fig(fig, key, "duplicates")


def _hue_choices(df):
    out = []
    for c in df.columns:
        try:
            if df[c].nunique(dropna=True) <= 20:
                out.append(c)
        except TypeError:          # unhashable values
            continue
    return out


def _charts(df, key):
    num, cat = _num_cols(df), _cat_cols(df)
    chart = st.selectbox("Chart type", CHARTS, key=_k(key, "chart_type"))

    with st.expander("Appearance", expanded=False):
        c = st.columns(5)
        w = c[0].slider("Width per plot", 3.0, 14.0, 5.5, 0.5, key=_k(key, "w"))
        h = c[1].slider("Height per plot", 2.0, 10.0, 4.0, 0.5, key=_k(key, "h"))
        ncols = c[2].number_input("Plots per row", 1, 6, 2, key=_k(key, "ncols"))
        grid = c[3].checkbox("Grid lines", True, key=_k(key, "grid"))
        palette = c[4].selectbox("Palette", PALETTES, key=_k(key, "palette"))
        title = st.text_input("Custom title (empty = automatic)", key=_k(key, "title"))
    ap = dict(w=w, h=h, ncols=int(ncols), palette=palette, grid=grid, title=title)

    hue_choices = _hue_choices(df)

    if chart in NUMERIC_CHARTS:
        if not num:
            st.warning("No numeric column in this dataset.")
            return
        cols = st.multiselect("Attributes to plot", num, default=num[:1], key=_k(key, "num_cols"))
        if not cols:
            st.info("Select at least one attribute.")
            return
        c = st.columns(2)
        layout = c[0].radio("Layout", ["One plot per attribute", "All attributes in one plot"],
                            horizontal=True, key=_k(key, "layout"))
        hue = None
        if layout.startswith("One"):
            hue_opt = c[1].selectbox("Color / group by", ["(none)"] + hue_choices, key=_k(key, "hue"))
            hue = None if hue_opt == "(none)" else hue_opt
            if hue in cols:
                st.caption(f"`{hue}` is also plotted: no grouping is applied to that plot.")
        o = _numeric_options(chart, key, hue)
        _draw_numeric(df, chart, cols, layout, hue, o, ap, key)

    elif chart in CATEGORY_CHARTS:
        allow_num = st.checkbox("Also allow numeric columns with few distinct values", False, key=_k(key, "allow_num"))
        pool = cat + ([c_ for c_ in num if df[c_].nunique() <= 30] if allow_num else [])
        if not pool:
            st.warning("No categorical column available.")
            return
        cols = st.multiselect("Attributes to plot", pool, default=pool[:1], key=_k(key, "cat_cols"))
        if not cols:
            st.info("Select at least one attribute.")
            return
        _draw_category(df, chart, cols, ap, key)

    elif chart == "Scatter plot":
        _draw_scatter(df, num, hue_choices, ap, key)


def _numeric_options(chart, key, hue):
    o = {}
    c = st.columns(4)
    if chart == "Histogram":
        mode = c[0].radio("Bins", ["Number of bins", "Automatic rule"], key=_k(key, "bin_mode"))
        if mode == "Number of bins":
            o["bins"] = int(c[1].number_input("Number of bins", 2, 500, 20, key=_k(key, "bins")))
        else:
            o["bins"] = c[1].selectbox("Rule", ["auto", "fd", "sturges", "sqrt", "doane", "scott", "rice"],
                                       key=_k(key, "bin_rule"))
        o["stat"] = c[2].selectbox("Y axis", ["count", "percent", "density", "probability", "frequency"],
                                   key=_k(key, "stat"))
        o["multiple"] = c[3].selectbox("Groups drawn as", ["layer", "stack", "dodge", "fill"],
                                       key=_k(key, "multiple")) if hue else "layer"
        c = st.columns(4)
        o["kde"] = c[0].checkbox("Add density curve", False, key=_k(key, "kde"))
        o["cumulative"] = c[1].checkbox("Cumulative", False, key=_k(key, "cum"))
        o["logy"] = c[2].checkbox("Log Y axis", False, key=_k(key, "logy"))
        o["lines"] = c[3].checkbox("Mean / median lines", False, key=_k(key, "lines"))
    elif chart == "Box plot":
        o["orient"] = c[0].radio("Orientation", ["vertical", "horizontal"], key=_k(key, "orient"))
        o["whis"] = c[1].number_input("Whisker factor (IQR)", 0.5, 5.0, 1.5, 0.1, key=_k(key, "whis"))
        o["points"] = c[2].checkbox("Show points", False, key=_k(key, "points"))
        o["notch"] = c[3].checkbox("Notch", False, key=_k(key, "notch"))
    return o


def _draw_numeric(df, chart, cols, layout, hue, o, ap, key):
    one_plot = layout.startswith("All")
    if one_plot:
        fig, ax = _single_fig(ap["w"] * 1.6, ap["h"] * 1.2)
        axes, targets = [ax], [list(cols)]
    else:
        fig, axes = _grid(len(cols), ap["ncols"], ap["w"], ap["h"])
        targets = [[c_] for c_ in cols]

    for ax, group in zip(axes, targets):
        name = group[0] if len(group) == 1 else None
        h = hue if (hue and name and hue not in group) else None
        try:
            data = _floatify(df[group + ([h] if h else [])], group)
            if h:
                data = data.dropna(subset=[h])
                data[h] = data[h].astype(str)
            if data[group].dropna(how="all").empty:
                raise ValueError("no numeric value to draw")
            _one_numeric_plot(ax, chart, data, group, name, h, o, ap["palette"])
        except Exception as e:  # e.g. KDE of a constant column
            ax.text(0.5, 0.5, f"Cannot draw: {e}", ha="center", va="center", wrap=True, transform=ax.transAxes)
            ax.set_axis_off()
        if ap["title"]:
            ax.set_title(ap["title"])
        elif name:
            ax.set_title(f"{chart}: {name}")
        else:
            ax.set_title(f"{chart}: {len(group)} attributes")
        ax.grid(ap["grid"], alpha=0.3)
    fig.tight_layout()
    _show_fig(fig, key, chart.split(" ")[0].lower())


def _one_numeric_plot(ax, chart, data, group, name, hue, o, palette):
    color = sns.color_palette(palette)[0]
    if chart == "Histogram":
        kwargs = dict(bins=o["bins"], stat=o["stat"], kde=o["kde"], cumulative=o["cumulative"], ax=ax)
        if hue:
            sns.histplot(data=data, x=name, hue=hue, multiple=o["multiple"], palette=palette, **kwargs)
        elif name:
            sns.histplot(data=data, x=name, color=color, **kwargs)
        else:
            sns.histplot(data=data[group], element="step", common_norm=False, palette=palette, **kwargs)
        if o["logy"]:
            ax.set_yscale("log")
        if o["lines"] and name:
            _mean_median(ax, data[name])
    elif chart == "Box plot":
        horiz = o["orient"] == "horizontal"
        orient = "h" if horiz else "v"
        kw = dict(whis=o["whis"], notch=o["notch"], ax=ax, orient=orient)
        if hue and name:
            if horiz:
                sns.boxplot(data=data, x=name, y=hue, palette=palette, **kw)
            else:
                sns.boxplot(data=data, x=hue, y=name, palette=palette, **kw)
        else:
            sns.boxplot(data=data[group], color=color, **kw)
        if o["points"]:
            pts = data.sample(min(len(data), 2000), random_state=0)
            sk = dict(color="black", alpha=0.35, size=2, ax=ax, orient=orient)
            if hue and name:
                (sns.stripplot(data=pts, x=name, y=hue, **sk) if horiz
                 else sns.stripplot(data=pts, x=hue, y=name, **sk))
            else:
                sns.stripplot(data=pts[group], **sk)


def _mean_median(ax, s):
    s = _clean(s)
    if s.empty:
        return
    ax.axvline(s.mean(), color="red", linestyle="--", label=f"mean = {s.mean():.2f}")
    ax.axvline(s.median(), color="green", linestyle=":", label=f"median = {s.median():.2f}")
    ax.legend()


def _draw_category(df, chart, cols, ap, key):
    c = st.columns(5)
    top_n = int(c[0].number_input("Show top N categories", 1, 100, 10, key=_k(key, "top_n")))
    other = c[1].checkbox("Group the rest as 'Other'", True, key=_k(key, "other"))
    include_na = c[2].checkbox("Show missing as a category", False, key=_k(key, "inc_na"))
    order = c[3].selectbox("Order", ["Count (desc)", "Count (asc)", "Label"], key=_k(key, "order"))
    pct = c[4].checkbox("Show percentages", True, key=_k(key, "pct"))
    opt = {}
    c = st.columns(3)
    if chart == "Bar chart":
        opt["horizontal"] = c[0].checkbox("Horizontal bars", False, key=_k(key, "barh"))
        opt["labels"] = c[1].checkbox("Value labels", True, key=_k(key, "barlab"))
    else:
        opt["angle"] = c[0].slider("Start angle", 0, 360, 90, key=_k(key, "angle"))

    fig, axes = _grid(len(cols), ap["ncols"], ap["w"], ap["h"])
    for ax, col in zip(axes, cols):
        vc = _counts(df[col], top_n, other, include_na, order)
        if vc.empty:
            ax.text(0.5, 0.5, "No values available to display", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_axis_off()
            continue
        colors = sns.color_palette(ap["palette"], len(vc))
        if chart == "Bar chart":
            vals = vc / vc.sum() * 100 if pct else vc
            if opt["horizontal"]:
                bars = ax.barh(vc.index.astype(str), vals.values, color=colors)
                ax.invert_yaxis()
                ax.set_xlabel("%" if pct else "count")
            else:
                bars = ax.bar(vc.index.astype(str), vals.values, color=colors)
                _rotate_x(ax)
                ax.set_ylabel("%" if pct else "count")
            if opt["labels"]:
                ax.bar_label(bars, labels=[f"{v:.1f}%" if pct else f"{int(v)}" for v in vals.values], fontsize=8)
            ax.grid(ap["grid"], alpha=0.3)
        else:
            ax.pie(vc.values, labels=vc.index.astype(str), colors=colors, startangle=opt["angle"],
                   autopct="%1.1f%%" if pct else None, textprops={"fontsize": 8})
            ax.axis("equal")
        ax.set_title(ap["title"] or f"{chart}: {col}")
    fig.tight_layout()
    _show_fig(fig, key, chart.split(" ")[0].lower())


def _draw_scatter(df, num, hue_choices, ap, key):
    if len(num) < 2:
        st.warning("Need at least two numeric columns.")
        return
    c = st.columns(4)
    x = c[0].selectbox("X axis", num, key=_k(key, "sc_x"))
    y = c[1].selectbox("Y axis", num, index=1, key=_k(key, "sc_y"))
    hue_opt = c[2].selectbox("Color by", ["(none)"] + hue_choices, key=_k(key, "sc_hue"))
    max_pts = int(c[3].number_input("Max points", 100, 200_000, 5000, key=_k(key, "sc_max")))
    c = st.columns(4)
    alpha = c[0].slider("Transparency", 0.05, 1.0, 0.6, 0.05, key=_k(key, "sc_alpha"))
    size = c[1].slider("Point size", 5, 200, 30, key=_k(key, "sc_size"))
    reg = c[2].checkbox("Regression line", False, key=_k(key, "sc_reg"))
    logs = c[3].multiselect("Log scale", ["X", "Y"], key=_k(key, "sc_log"))
    if x == y:
        st.warning("Choose different columns for the X and Y axes.")
        return
    hue = None if hue_opt == "(none)" else hue_opt
    if hue in (x, y):
        st.caption("The color column is also an axis: no coloring applied.")
        hue = None
    data = _floatify(df[[x, y] + ([hue] if hue else [])], [x, y]).dropna()
    if hue:
        data[hue] = data[hue].astype(str)
    if "X" in logs:
        data = data[data[x] > 0]
    if "Y" in logs:
        data = data[data[y] > 0]
    if data.empty:
        st.warning("No valid rows are available for this scatter plot.")
        return
    if data[x].nunique() < 2 or data[y].nunique() < 2:
        st.warning("The scatter plot needs at least two distinct values on each axis.")
        return
    if len(data) > max_pts:
        data = data.sample(max_pts, random_state=0)
    fig, ax = _single_fig(ap["w"] * 1.4, ap["h"] * 1.2)
    sns.scatterplot(data=data, x=x, y=y, hue=hue, palette=ap["palette"] if hue else None,
                    color=None if hue else sns.color_palette(ap["palette"])[0],
                    alpha=alpha, s=size, ax=ax)
    if reg:
        sns.regplot(data=data, x=x, y=y, scatter=False, color="black", ci=None, ax=ax)
    if "X" in logs:
        ax.set_xscale("log")
    if "Y" in logs:
        ax.set_yscale("log")
    ax.set_title(ap["title"] or f"{y} vs {x}  (r = {data[x].corr(data[y]):.2f})")
    ax.grid(ap["grid"], alpha=0.3)
    _show_fig(fig, key, "scatter")


def draw_pair(df, num, hue_choices, ap, key):
    """Pair plot (not listed in CHARTS; kept for callers that use it)."""
    if len(num) < 2:
        st.warning("Need at least two numeric columns.")
        return
    c = st.columns(3)
    cols = c[0].multiselect("Attributes (max 6)", num, default=num[:4], max_selections=6, key=_k(key, "pp_cols"))
    hue_opt = c[1].selectbox("Color by", ["(none)"] + hue_choices, key=_k(key, "pp_hue"))
    diag = c[2].selectbox("Diagonal", ["hist", "kde"], key=_k(key, "pp_diag"))
    max_pts = int(st.number_input("Max rows used", 100, 2_000, 1000, key=_k(key, "pp_max")))
    if len(cols) < 2:
        st.info("Select at least two attributes.")
        return
    hue = None if hue_opt == "(none)" or hue_opt in cols else hue_opt
    data = _floatify(df[cols + ([hue] if hue else [])], cols).dropna()
    if hue:
        data[hue] = data[hue].astype(str)
    if data.empty:
        st.warning("No complete rows are available for the selected pair plot attributes.")
        return
    if len(data) > max_pts:
        data = data.sample(max_pts, random_state=0)
    try:
        g = sns.pairplot(data, hue=hue, diag_kind=diag, palette=ap["palette"] if hue else None,
                         plot_kws={"alpha": 0.5, "s": 15})
    except Exception as exc:       # e.g. KDE of a constant column
        st.warning(f"Cannot draw the pair plot: {exc}")
        return
    if ap["title"]:
        g.figure.suptitle(ap["title"], y=1.02)
    _show_fig(g.figure, key, "pairplot")


def correlation(df, key):
    num = _num_cols(df)
    if len(num) < 2:
        st.warning("Need at least two numeric columns.")
        return
    c = st.columns([3, 1])
    cols = c[0].multiselect("Attributes", num, default=num[:15], key=_k(key, "co_cols"))
    method = c[1].radio("Method", ["pearson", "spearman"], key=_k(key, "co_method"))
    if len(cols) < 2:
        st.info("Select at least two attributes.")
        return
    data = _floatify(df[cols], cols)
    constant = [c_ for c_ in cols if data[c_].nunique(dropna=True) < 2]
    if constant:
        st.warning(f"Constant column(s) have no correlation and are left out: {', '.join(map(str, constant))}.")
        cols = [c_ for c_ in cols if c_ not in constant]
        if len(cols) < 2:
            st.info("Fewer than two non-constant attributes remain.")
            return
        data = data[cols]

    c = st.columns(5)
    annot = c[0].checkbox("Show numbers", True, key=_k(key, "co_annot"))
    tri = c[1].checkbox("Lower triangle only", False, key=_k(key, "co_tri"))
    cmap = c[2].selectbox("Colors", ["coolwarm", "RdBu_r", "vlag", "viridis", "magma"], key=_k(key, "co_cmap"))
    dec = int(c[3].number_input("Decimals", 0, 4, 2, key=_k(key, "co_dec")))
    size = c[4].slider("Figure size", 4, 16, 8, key=_k(key, "co_size"))
    corr = data.corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1) if tri else None   # keep the diagonal
    fig, ax = _single_fig(size, size * 0.85)
    sns.heatmap(corr, annot=annot, fmt=f".{dec}f", cmap=cmap, vmin=-1, vmax=1, mask=mask,
                square=True, linewidths=0.4, ax=ax)
    ax.set_title(f"Correlation matrix ({method})")
    _show_fig(fig, key, "correlation")

    thr = st.number_input("List pairs with absolute correlation above", 0.0, 1.0, 0.9, 0.05, key=_k(key, "co_thr"))
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().reset_index()
    pairs.columns = ["attribute 1", "attribute 2", "correlation"]
    pairs = pairs[pairs["correlation"].abs() >= thr].sort_values(
        "correlation", key=lambda s: s.abs(), ascending=False)
    if pairs.empty:
        st.success(f"No pair above {thr}.")
    else:
        st.dataframe(pairs, hide_index=True)
        st.caption("Two strongly correlated attributes carry almost the same information: "
                   "consider dropping one of them.")
    with st.expander("Correlation matrix as a table"):
        st.dataframe(corr.round(dec))


def categories(df, key):
    cat = _cat_cols(df)
    allow_num = st.checkbox("Also list numeric columns with few distinct values", True, key=_k(key, "ca_allow"))
    pool = cat + ([c_ for c_ in _num_cols(df) if df[c_].nunique() <= 30] if allow_num else [])
    if not pool:
        st.info("No categorical column found.")
        return
    c = st.columns([2, 1, 1])
    col = c[0].selectbox("Attribute", pool, key=_k(key, "ca_col"))
    top_n = int(c[1].number_input("Top N", 1, 500, 20, key=_k(key, "ca_top")))
    inc_na = c[2].checkbox("Include missing", True, key=_k(key, "ca_na"))
    vc = df[col].value_counts(dropna=not inc_na)
    vc = vc[vc > 0]                                    # unused category levels
    tab = pd.DataFrame({"value": vc.index.astype(object).map(_label).astype(str),
                        "count": vc.values})
    tab["%"] = (tab["count"] / max(tab["count"].sum(), 1) * 100).round(2)
    tab["cumulative %"] = tab["%"].cumsum().round(2)
    present = df[col].value_counts()
    present = present[present > 0]
    m = st.columns(3)
    m[0].metric("Distinct values", int(df[col].nunique(dropna=True)))
    m[1].metric("Most frequent", _label(present.index[0]) if len(present) else "-")
    m[2].metric("Missing", int(df[col].isna().sum()))
    st.dataframe(tab.head(top_n), hide_index=True)
    _download_df(tab, "Download full table (CSV)", f"value_counts_{col}.csv", _k(key, "ca_dl"))
    st.caption("Look for typos or inconsistent spelling (for example 'Male', 'male', 'M'): "
               "they appear as separate rows and may need correcting.")


def target_balance(df, key, target):
    options = df.columns.tolist()
    idx = options.index(target) if target in options else len(options) - 1
    col = st.selectbox("Target column", options, index=idx, key=_k(key, "tb_col"))
    s = df[col]
    n_missing = int(s.isna().sum())

    if pdt.is_numeric_dtype(s) and not pdt.is_bool_dtype(s) and s.nunique() > 20:
        st.warning(f"`{col}` looks continuous ({s.nunique()} distinct values). Classification needs a "
                   "discrete target: use 'Discretize target' in the preprocessing phase.")
        fig, ax = _single_fig(6, 3.5)
        sns.histplot(_clean(s), bins=30, ax=ax)
        ax.set_title(f"Distribution of {col}")
        _show_fig(fig, key, "target_hist")
        return

    if n_missing:
        st.error(f"{n_missing} row(s) have no value for the target. Splitting will fail until "
                 "they are handled in Preprocessing.")
    vc = s.value_counts(dropna=True)
    vc = vc[vc > 0]
    if len(vc) < 2:
        st.error("The target has a single class: classification needs at least two.")
        return
    if vc.min() < 2:
        st.warning("A class has only 1 row: the stratified split is disabled.")
    if len(vc) > 50:
        st.warning(f"{len(vc)} classes: this looks like an identifier, not a class label. "
                   "Showing the 50 largest.")
        vc = vc.head(50)

    tab = pd.DataFrame({"class": vc.index.astype(object).map(_label).astype(str), "count": vc.values})
    tab["%"] = (tab["count"] / tab["count"].sum() * 100).round(2)
    c = st.columns(3)
    ratio = vc.max() / max(vc.min(), 1)
    c[0].metric("Classes", len(vc))
    c[1].metric("Majority / minority ratio", f"{ratio:.1f}")
    c[2].metric("Smallest class", f"{tab['%'].min():.1f}%")
    st.dataframe(tab, hide_index=True)
    if ratio > 3:
        st.warning("The classes are imbalanced: accuracy alone will be misleading. Look at recall, F1 and the "
                   "confusion matrix, and use stratified splitting.")
    kind = st.radio("Chart", ["Bar chart", "Pie chart", "Donut chart"], horizontal=True, key=_k(key, "tb_chart"))
    pal = st.selectbox("Palette", PALETTES, key=_k(key, "tb_pal"))
    colors = sns.color_palette(pal, len(tab))
    fig, ax = _single_fig(5.5, 4)
    if kind == "Bar chart":
        bars = ax.bar(tab["class"], tab["count"], color=colors)
        ax.bar_label(bars, labels=[f"{p}%" for p in tab["%"]])
        ax.set_ylabel("count")
        if len(tab) > 6:
            _rotate_x(ax)
    else:
        ax.pie(tab["count"], labels=tab["class"], colors=colors, autopct="%1.1f%%", startangle=90,
               wedgeprops=dict(width=0.45) if kind == "Donut chart" else None)
        ax.axis("equal")
    ax.set_title(f"Class balance: {col}")
    _show_fig(fig, key, "target_balance")