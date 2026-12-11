import io
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

SECTIONS = [
    "Overview", "Data view", "Types & info", "Statistics",
    "Missing values", "Duplicates", "Charts", "Correlation",
    "Categories", "Target balance",
]
CHARTS = [
    "Histogram", "Box plot", "Bar chart", "Pie chart", "Scatter plot",
]
NUMERIC_CHARTS = {"Histogram", "Box plot"}
CATEGORY_CHARTS = {"Bar chart", "Pie chart"}
PALETTES = ["deep", "muted", "pastel", "bright", "dark", "colorblind",
            "Set2", "tab10", "viridis", "coolwarm", "rocket", "mako"]



def _k(key, name):
    return f"{key}_{name}"


def _num_cols(df):
    return df.select_dtypes(include="number").columns.tolist()


def _cat_cols(df):
    return df.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()


def _clean(s):
    """Numeric series without inf / NaN (charts cannot draw them)."""
    return s.replace([np.inf, -np.inf], np.nan).dropna()


def _grid(n, ncols, w, h):
    """Create a grid of n subplots with `ncols` columns; rows are computed."""
    ncols = max(1, min(int(ncols), n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, list(flat[:n])


def _show_fig(fig, key, name):
    """Display a matplotlib figure + a PNG download button."""
    st.pyplot(fig, clear_figure=False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    st.download_button("Download chart (PNG)", buf, file_name=f"{name}.png",
                       mime="image/png", key=_k(key, f"dl_{name}"))
    plt.close(fig)


def _download_df(df, label, file_name, key):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"),
                       file_name=file_name, mime="text/csv", key=key)


def _counts(series, top_n, group_other, include_na, order):
    """value_counts with top-N, optional 'Other' group, optional NaN category."""
    vc = series.value_counts(dropna=not include_na)
    vc.index = vc.index.map(
        lambda value: (
            "(missing)"
            if pd.isna(value)
            else value.decode("utf-8", errors="replace")
            if isinstance(value, (bytes, np.bytes_))
            else str(value)
        )
    )
    if order == "Label":
        full = vc.sort_index()
    elif order == "Count (asc)":
        full = vc.sort_values(ascending=True)
    else:
        full = vc.sort_values(ascending=False)
    top = vc.sort_values(ascending=False).head(top_n)
    rest = vc.sort_values(ascending=False).iloc[top_n:].sum()
    if order == "Label":
        top = top.sort_index()
    elif order == "Count (asc)":
        top = top.sort_values(ascending=True)
    if group_other and rest > 0:
        top = pd.concat([top, pd.Series({"Other": rest})])
    return top if len(vc) > top_n else full



def render_explore(df, target=None, key="exp"):
    """Render the whole exploration phase for a DataFrame."""
    if df is None or len(df.columns) == 0:
        st.info("Import a dataset first.")
        return

    section = st.radio("Section", SECTIONS, horizontal=True, key=_k(key, "section"))
    st.divider()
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
    miss = int(df.isna().sum().sum())
    dup = int(df.duplicated().sum())

    c = st.columns(4)
    c[0].metric("Rows", f"{n_rows:,}")
    c[1].metric("Columns", f"{n_cols:,}")
    c[2].metric("Numeric / Categorical", f"{n_num} / {n_cat}")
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
                obs.append(f"`{col}` is skewed (skewness = {sk:.2f}): look at the histogram, consider a transform or outlier handling.")
    for col in df.columns:
        if df[col].nunique(dropna=True) <= 1:
            obs.append(f"`{col}` is constant (at most one distinct value): it carries no information, consider dropping it.")
        pct = df[col].isna().mean() * 100
        if pct > miss_thr:
            obs.append(f"`{col}` has {pct:.1f}% missing values: imputation may be unreliable, consider dropping the column.")
    for col in _cat_cols(df):
        if df[col].nunique() > card_thr:
            obs.append(f"`{col}` has {df[col].nunique()} categories: One-Hot encoding would create too many columns.")
    if dup:
        obs.append(f"{dup} duplicate rows found: check the Duplicates section.")
    if obs:
        for o in obs:
            st.markdown(f"- {o}")
    else:
        st.success("Nothing suspicious detected with the current thresholds.")


def _data_view(df, key):
    c = st.columns([2, 1, 1])
    mode = c[0].radio("Rows to show", ["Head", "Tail", "Random sample", "Row range"],
                      horizontal=True, key=_k(key, "dv_mode"))
    total = len(df)
    if mode == "Row range":
        start = c[1].number_input("From row", 0, max(total - 1, 0), 0, key=_k(key, "dv_start"))
        end = c[2].number_input("To row (excluded)", 1, total, min(10, total), key=_k(key, "dv_end"))
        view = df.iloc[int(start):int(end)]
    else:
        n = c[1].number_input("How many rows", 1, max(total, 1), min(5, total), key=_k(key, "dv_n"))
        if mode == "Head":
            view = df.head(int(n))
        elif mode == "Tail":
            view = df.tail(int(n))
        else:
            seed = c[2].number_input("Random seed", 0, 10_000, 42, key=_k(key, "dv_seed"))
            view = df.sample(int(min(n, total)), random_state=int(seed))

    c = st.columns([3, 2, 1, 1])
    cols = c[0].multiselect("Columns", df.columns.tolist(), default=df.columns.tolist(), key=_k(key, "dv_cols"))
    sort_col = c[1].selectbox("Sort by", ["(none)"] + df.columns.tolist(), key=_k(key, "dv_sort"))
    asc = c[2].checkbox("Ascending", True, key=_k(key, "dv_asc"))
    only_na = c[3].checkbox("Only rows with missing", False, key=_k(key, "dv_na"))

    if only_na:
        view = view[view.isna().any(axis=1)]
    if cols:
        view = view[cols]
    if sort_col != "(none)" and sort_col in view.columns:
        view = view.sort_values(sort_col, ascending=asc)
    st.caption(f"Showing {len(view):,} of {total:,} rows and {view.shape[1]} of {df.shape[1]} columns.")
    st.dataframe(view)
    _download_df(view, "Download this view (CSV)", "view.csv", _k(key, "dv_dl"))

def _types_info(df, key):
    info = pd.DataFrame({
        "column": df.columns,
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
        info = info[info["column"].str.contains(search, case=False, na=False)]
    st.dataframe(info, hide_index=True)

    with st.expander("df.info() output"):
        buf = io.StringIO()
        df.info(buf=buf)
        st.code(buf.getvalue())

    view = st.radio("Show dtype distribution as", ["Nothing", "Bar chart", "Pie chart"],
                    horizontal=True, key=_k(key, "ti_chart"))
    if view != "Nothing":
        vc = df.dtypes.astype(str).value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.5))
        if view == "Bar chart":
            ax.bar(vc.index, vc.values, color=sns.color_palette("deep", len(vc)))
            ax.set_ylabel("columns")
        else:
            ax.pie(vc.values, labels=vc.index, autopct="%1.0f%%", colors=sns.color_palette("deep", len(vc)))
        ax.set_title("Column types")
        _show_fig(fig, key, "dtypes")


# Names shown to the user -> type names understood by apply_type_changes().
_PROPOSAL_TYPES = {"float": "numeric (coerce errors to NaN)", "integer": "integer",
                   "datetime": "datetime", "boolean": "boolean"}
_DATE_PATTERN = r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"


def detect_type_issues(df, min_ratio=0.95):
    
    rows = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) \
                or pd.api.types.is_datetime64_any_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
            continue
        values = s.dropna().astype(str).str.strip()
        values = values[values != ""]
        if values.empty:
            continue
        example, note, proposed, bad = str(values.iloc[0]), "", None, 0

        numbers = pd.to_numeric(values, errors="coerce")
        ok = numbers.notna()
        leading_zero = values.str.match(r"^[+-]?0\d+$").any()      # codes like 007 or 01234
        if ok.mean() >= min_ratio and not leading_zero:
            clean = numbers[ok]
            finite = np.isfinite(clean).all()
            whole = finite and (clean == clean.round()).all() and clean.abs().max() < 2 ** 53
            proposed, bad = ("integer" if whole else "float"), int((~ok).sum())
            if values[ok].nunique() <= 5 and len(values) >= 20:
                note = f"only {values[ok].nunique()} distinct values: may be a categorical code"
        elif leading_zero and ok.mean() >= min_ratio:
            continue                                                  # identifier-like codes: keep as text
        else:
            lowered = values.str.lower()
            if set(lowered.unique()) <= {"true", "false"}:
                proposed = "boolean"
            elif values.str.match(_DATE_PATTERN).mean() >= min_ratio:
                sample = values.head(1000)
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
                if parsed.notna().mean() >= min_ratio:
                    proposed = "datetime"
                    bad = int(pd.to_datetime(values, errors="coerce", format="mixed").isna().sum())
                    note = "day/month order is guessed; classifiers cannot use dates directly"
        if proposed:
            rows.append({"Column": str(col), "Current type": str(s.dtype), "Proposed type": proposed,
                         "Non-convertible": bad, "Example": example, "Note": note})
    return pd.DataFrame(rows, columns=["Column", "Current type", "Proposed type",
                                       "Non-convertible", "Example", "Note"])


def type_correction_panel(df, key="exp_types"):
    
    st.markdown("**Type correction**")
    proposals = detect_type_issues(df)
    if proposals.empty:
        st.caption("No obviously wrong column type detected. You can still convert columns by hand.")
    else:
        st.caption("Columns whose content suggests a different type. Tick the conversions you accept.")
        tick_all = st.toggle("Tick all suggestions", key=_k(key, "tick_all"))
        table = proposals.copy()
        table.insert(0, "Convert", bool(tick_all))
        signature = abs(hash(tuple(proposals["Column"]) + tuple(proposals["Proposed type"])))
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
            except ValueError as exc:
                st.error(str(exc))
                return None
            return changes

    with st.expander("Manual conversion", expanded=proposals.empty):
        cols = st.multiselect("Columns to convert", df.columns.tolist(), key=_k(key, "cols"))
        new_type = st.selectbox("Convert to", ["numeric (coerce errors to NaN)", "integer",
                                               "category", "text", "datetime", "boolean"],
                                key=_k(key, "type"))
        if cols:
            changes = {c: new_type for c in cols}
            try:
                preview = apply_type_changes(df[cols], changes)
            except ValueError as exc:
                st.error(str(exc))
                return None
            lost = {c: int(preview[c].isna().sum() - df[c].isna().sum()) for c in cols}
            st.caption("New missing values created by the conversion: "
                       + ", ".join(f"{c}: {n}" for c, n in lost.items()))
            if st.button("Apply conversion", key=_k(key, "apply")):
                return changes
    return None



def apply_type_changes(df, changes):
    out = df.copy()

    for col, t in changes.items():

        if t.startswith("numeric") or t == "integer":

            # Clean quotation marks and spaces
            cleaned = (
                out[col]
                .astype("string")
                .str.strip()
                .str.replace(r'^[\'"]+|[\'"]+$', '', regex=True)
                .str.strip()
            )

            # Preserve missing and empty values
            missing_mask = out[col].isna() | cleaned.eq("")
            cleaned = cleaned.mask(missing_mask)

            # Convert to numeric
            converted = pd.to_numeric(cleaned, errors="coerce")

            # Detect invalid values
            invalid_mask = ~missing_mask & converted.isna()

            if invalid_mask.any():
                examples = out.loc[invalid_mask, col].head(10).tolist()
                raise ValueError(
                    f"Cannot convert column '{col}' to numeric. "
                    f"Invalid values: {examples}"
                )

            if t == "integer":

                # Reject real decimal values
                fractional = converted.notna() & (converted % 1 != 0)

                if fractional.any():
                    examples = out.loc[fractional, col].head(10).tolist()
                    raise ValueError(
                        f"Column '{col}' contains decimal values: {examples}. "
                        "Use Numeric instead."
                    )

                try:
                    out[col] = converted.astype("Int64")
                except (TypeError, ValueError, OverflowError):
                    raise ValueError(
                        f"Column '{col}' contains values outside "
                        "the supported Integer range."
                    ) from None

            else:
                out[col] = converted

        elif t == "category":
            out[col] = out[col].astype("category")

        elif t == "text":
            out[col] = out[col].astype(str).where(out[col].notna())

        elif t == "datetime":
            out[col] = pd.to_datetime(out[col], errors="coerce")

        elif t == "boolean":
            converted = []
            invalid = []

            for value in out[col]:
                if pd.isna(value):
                    converted.append(pd.NA)

                elif isinstance(value, (bool, np.bool_)):
                    converted.append(bool(value))

                elif isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
                    converted.append(bool(value))

                elif isinstance(value, str) and value.strip().casefold() in {
                    "true", "false", "1", "0"
                }:
                    converted.append(value.strip().casefold() in {"true", "1"})

                else:
                    invalid.append(value)
                    converted.append(pd.NA)

            if invalid:
                examples = ", ".join(repr(value) for value in invalid[:5])
                more = " and other values" if len(invalid) > 5 else ""

                raise ValueError(
                    f"Cannot convert column '{col}' to boolean. "
                    f"Unsupported value(s): {examples}{more}. "
                    "Use True, False, 1, 0, or missing values."
                )

            out[col] = pd.array(converted, dtype="boolean")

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
            d = df[cols].describe(percentiles=[p / 100 for p in pct]).T
            if add_var:
                d["variance"] = df[cols].var()
            if add_rng:
                d["range"] = d["max"] - d["min"]
            st.dataframe(d)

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
        st.caption("Fences = Q1 - factor x IQR and Q3 + factor x IQR. A binary column has an IQR of 0 or 1, "
                   "so its outlier count is meaningless (see the warning in TP1 step 5).")

    elif kind == "Categorical summary":
        cols = st.multiselect("Columns", cat, default=cat, key=_k(key, "st_cols_cat"))
        if cols:
            st.dataframe(df[cols].describe().T)
        else:
            st.info("No categorical column selected.")
    else:
        d = df.describe(include="all").T
        st.dataframe(d)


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
    })
    if only:
        tab = tab[tab["missing"] > 0]
    tab = tab[tab["missing %"] >= thr].sort_values("missing", ascending=False)
    st.dataframe(tab, hide_index=True)
    if tab.empty:
        st.success("No column matches (no missing values with these filters).")

    chart = st.radio("Chart", ["Nothing", "Bar chart", "Pie (one column)"],
                     horizontal=True, key=_k(key, "ms_chart"))
    if chart == "Bar chart" and not tab.empty:
        c = st.columns(3)
        horiz = c[0].checkbox("Horizontal", True, key=_k(key, "ms_h"))
        as_pct = c[1].checkbox("Show %", True, key=_k(key, "ms_pct"))
        color = c[2].selectbox("Palette", PALETTES, key=_k(key, "ms_pal"))
        vals = tab["missing %"] if as_pct else tab["missing"]
        fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * len(tab))) if horiz else (max(6, 0.5 * len(tab)), 4))
        pal = sns.color_palette(color, len(tab))
        if horiz:
            ax.barh(tab["column"], vals, color=pal)
            ax.invert_yaxis()
            ax.set_xlabel("missing %" if as_pct else "missing values")
        else:
            ax.bar(tab["column"], vals, color=pal)
            ax.set_ylabel("missing %" if as_pct else "missing values")
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_title("Missing values per column")
        _show_fig(fig, key, "missing_bar")
    elif chart == "Pie (one column)" and cols:
        col = st.selectbox("Column", cols, key=_k(key, "ms_piecol"))
        m = int(df[col].isna().sum())
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie([m, len(df) - m], labels=["missing", "present"], autopct="%1.1f%%",
               colors=["#d9534f", "#5bc0de"], startangle=90)
        ax.set_title(col)
        _show_fig(fig, key, "missing_pie")

    st.subheader("Inspect the rows of one column")
    with_na = [c_ for c_ in df.columns if df[c_].isna().any()]
    if with_na:
        c = st.columns([2, 1])
        col = c[0].selectbox("Column", with_na, key=_k(key, "ms_inspect"))
        n = c[1].number_input("Rows to show", 1, 1000, 10, key=_k(key, "ms_inspect_n"))
        st.dataframe(df[df[col].isna()].head(int(n)))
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
    n = c[0].number_input("Rows to display", 1, max(n_dup, 1), min(20, n_dup), key=_k(key, "du_n"))
    sort_adjacent = c[1].checkbox("Put identical rows next to each other", True, key=_k(key, "du_sort"))
    dups = df[mask]
    if sort_adjacent:
        dups = dups.sort_values(subset or df.columns.tolist(), kind="stable")
    st.dataframe(dups.head(int(n)))
    _download_df(dups, "Download duplicate rows (CSV)", "duplicates.csv", _k(key, "du_dl"))

    chart = st.radio("Chart", ["Nothing", "Bar chart", "Pie chart"], horizontal=True, key=_k(key, "du_chart"))
    if chart != "Nothing":
        vals = [len(df) - n_dup, n_dup]
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        if chart == "Pie chart":
            ax.pie(vals, labels=["unique", "duplicate"], autopct="%1.1f%%", colors=["#5bc0de", "#d9534f"])
        else:
            ax.bar(["unique", "duplicate"], vals, color=["#5bc0de", "#d9534f"])
            ax.set_ylabel("rows")
        _show_fig(fig, key, "duplicates")



def _charts(df, key):
    num, cat = _num_cols(df), _cat_cols(df)
    chart = st.selectbox("Chart type", CHARTS, key=_k(key, "chart_type"))

    with st.expander("Appearance", expanded=False):
        c = st.columns(4)
        w = c[0].slider("Width per plot", 3.0, 14.0, 5.5, 0.5, key=_k(key, "w"))
        h = c[1].slider("Height per plot", 2.0, 10.0, 4.0, 0.5, key=_k(key, "h"))
        ncols = c[2].number_input("Plots per row", 1, 6, 2, key=_k(key, "ncols"))
        grid = c[3].checkbox("Grid lines", True, key=_k(key, "grid"))
        title = st.text_input("Custom title (empty = automatic)", key=_k(key, "title"))
    ap = dict(w=w, h=h, ncols=ncols, palette="deep", grid=grid, title=title)

    hue_choices = [c_ for c_ in df.columns if df[c_].nunique(dropna=True) <= 20]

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
    sns.set_palette(ap["palette"])
    one_plot = layout.startswith("All")
    if one_plot:
        fig, axes = plt.subplots(1, 1, figsize=(ap["w"] * 1.6, ap["h"] * 1.2))
        axes = [axes]
        targets = [cols]
    else:
        fig, axes = _grid(len(cols), ap["ncols"], ap["w"], ap["h"])
        targets = [[c_] for c_ in cols]

    for ax, group in zip(axes, targets):
        name = group[0] if len(group) == 1 else None
        try:
            data = df[group].replace([np.inf, -np.inf], np.nan)
            if hue:
                data = df[group + [hue]].replace([np.inf, -np.inf], np.nan)
            _one_numeric_plot(ax, chart, data, group, name, hue, o)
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


def _one_numeric_plot(ax, chart, data, group, name, hue, o):
    wide = data[group] if not hue else data
    if chart == "Histogram":
        kwargs = dict(bins=o["bins"], stat=o["stat"], kde=o["kde"], cumulative=o["cumulative"], ax=ax)
        if hue:
            sns.histplot(data=data, x=name, hue=hue, multiple=o["multiple"], **kwargs)
        elif name:
            sns.histplot(data=data, x=name, **kwargs)
        else:
            sns.histplot(data=data[group], element="step", common_norm=False, **kwargs)
        if o["logy"]:
            ax.set_yscale("log")
        if o["lines"] and name:
            _mean_median(ax, data[name])
    elif chart == "Density (KDE)":
        kw = dict(bw_adjust=o["bw"], fill=o["fill"], ax=ax)
        if hue:
            sns.kdeplot(data=data, x=name, hue=hue, **kw)
        elif name:
            sns.kdeplot(data=data, x=name, **kw)
        else:
            sns.kdeplot(data=data[group], **kw)
        if o["lines"] and name:
            _mean_median(ax, data[name])
    elif chart == "ECDF":
        kw = dict(complementary=o["complementary"], ax=ax)
        if hue:
            sns.ecdfplot(data=data, x=name, hue=hue, **kw)
        elif name:
            sns.ecdfplot(data=data, x=name, **kw)
        else:
            sns.ecdfplot(data=data[group], **kw)
    elif chart == "Box plot":
        horiz = o["orient"] == "horizontal"
        kw = dict(whis=o["whis"], notch=o["notch"], ax=ax, orient="h" if horiz else "v")
        if hue and name:
            if horiz:
                sns.boxplot(data=data, x=name, y=hue, **kw)
            else:
                sns.boxplot(data=data, x=hue, y=name, **kw)
        else:
            sns.boxplot(data=data[group], **kw)
        if o["points"]:
            sk = dict(color="black", alpha=0.35, size=2, ax=ax, orient="h" if horiz else "v")
            if hue and name:
                (sns.stripplot(data=data, x=name, y=hue, **sk) if horiz else sns.stripplot(data=data, x=hue, y=name, **sk))
            else:
                sns.stripplot(data=data[group], **sk)
    elif chart == "Violin plot":
        horiz = o["orient"] == "horizontal"
        inner = None if o["inner"] == "none" else o["inner"]
        kw = dict(inner=inner, ax=ax, orient="h" if horiz else "v")
        if hue and name:
            if horiz:
                sns.violinplot(data=data, x=name, y=hue, **kw)
            else:
                sns.violinplot(data=data, x=hue, y=name, **kw)
        else:
            sns.violinplot(data=data[group], **kw)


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
    elif chart == "Pie chart":
        opt["angle"] = c[0].slider("Start angle", 0, 360, 90, key=_k(key, "angle"))
    else:
        opt["angle"] = c[0].slider("Start angle", 0, 360, 90, key=_k(key, "angle_d"))
        opt["ring"] = c[1].slider("Ring thickness", 0.1, 0.9, 0.4, 0.05, key=_k(key, "ring"))

    fig, axes = _grid(len(cols), ap["ncols"], ap["w"], ap["h"])
    for ax, col in zip(axes, cols):
        vc = _counts(df[col], top_n, other, include_na, order)
        if vc.empty:
            ax.text(
                0.5,
                0.5,
                "No values available to display",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            continue
        colors = sns.color_palette(ap["palette"], len(vc))
        if chart == "Bar chart":
            vals = vc / vc.sum() * 100 if pct else vc
            if opt["horizontal"]:
                bars = ax.barh(vc.index.astype(str), vals.values, color=colors)
                ax.invert_yaxis()
            else:
                bars = ax.bar(vc.index.astype(str), vals.values, color=colors)
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            if opt["labels"]:
                ax.bar_label(bars, labels=[f"{v:.1f}%" if pct else f"{int(v)}" for v in vals.values], fontsize=8)
            ax.set_ylabel("%" if pct and not opt["horizontal"] else "count")
        else:
            wedge = dict(width=opt["ring"]) if chart == "Donut chart" else None
            ax.pie(vc.values, labels=vc.index.astype(str), colors=colors, startangle=opt["angle"],
                   autopct="%1.1f%%" if pct else None, wedgeprops=wedge, textprops={"fontsize": 8})
            ax.axis("equal")
        ax.set_title(ap["title"] or f"{chart}: {col}")
        if chart == "Bar chart":
            ax.grid(ap["grid"], alpha=0.3)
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
    data = df[[x, y] + ([hue_opt] if hue_opt != "(none)" and hue_opt not in (x, y) else [])]
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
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
    sns.set_palette(ap["palette"])
    fig, ax = plt.subplots(figsize=(ap["w"] * 1.4, ap["h"] * 1.2))
    sns.scatterplot(data=data, x=x, y=y, hue=None if hue_opt == "(none)" else hue_opt,
                    alpha=alpha, s=size, ax=ax)
    if reg:
        sns.regplot(data=data, x=x, y=y, scatter=False, color="black", ax=ax)
    if "X" in logs:
        ax.set_xscale("log")
    if "Y" in logs:
        ax.set_yscale("log")
    ax.set_title(ap["title"] or f"{y} vs {x}  (r = {data[x].corr(data[y]):.2f})")
    ax.grid(ap["grid"], alpha=0.3)
    _show_fig(fig, key, "scatter")


def _draw_line(df, num, ap, key):
    if not num:
        st.warning("No numeric column.")
        return
    c = st.columns(3)
    x = c[0].selectbox("X axis", ["(row index)"] + df.columns.tolist(), key=_k(key, "ln_x"))
    ys = c[1].multiselect("Y attributes", num, default=num[:1], key=_k(key, "ln_y"))
    max_pts = int(c[2].number_input("Max points", 100, 200_000, 5000, key=_k(key, "ln_max")))
    if not ys:
        st.info("Select at least one Y attribute.")
        return
    data = df.copy()
    if x != "(row index)":
        data = data.sort_values(x)
    data = data.head(max_pts)
    xs = data.index if x == "(row index)" else data[x]
    fig, ax = plt.subplots(figsize=(ap["w"] * 1.6, ap["h"] * 1.2))
    for y in ys:
        ax.plot(xs, data[y], label=y)
    ax.legend()
    ax.set_xlabel(x)
    ax.set_title(ap["title"] or "Line plot")
    ax.grid(ap["grid"], alpha=0.3)
    _show_fig(fig, key, "line")


def draw_pair(df, num, hue_choices, ap, key):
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
    hue = None if hue_opt == "(none)" else hue_opt
    data = df[cols + ([hue] if hue and hue not in cols else [])]
    if len(data) > max_pts:
        data = data.sample(max_pts, random_state=0)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        st.warning("No complete rows are available for the selected pair plot attributes.")
        return
    g = sns.pairplot(data, hue=hue, diag_kind=diag, palette=ap["palette"] if hue else None,
                     plot_kws={"alpha": 0.5, "s": 15})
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
    method = c[1].radio("Method", ["pearson"], key=_k(key, "co_method"))
    if len(cols) < 2:
        st.info("Select at least two attributes.")
        return
    c = st.columns(5)
    annot = c[0].checkbox("Show numbers", True, key=_k(key, "co_annot"))
    tri = c[1].checkbox("Lower triangle only", False, key=_k(key, "co_tri"))
    cmap = c[2].selectbox("Colors", ["coolwarm", "RdBu_r", "vlag", "viridis", "magma"], key=_k(key, "co_cmap"))
    dec = int(c[3].number_input("Decimals", 0, 4, 2, key=_k(key, "co_dec")))
    size = c[4].slider("Figure size", 4, 16, 8, key=_k(key, "co_size"))
    corr = df[cols].replace([np.inf, -np.inf], np.nan).corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool)) if tri else None
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(corr, annot=annot, fmt=f".{dec}f", cmap=cmap, vmin=-1, vmax=1, mask=mask,
                square=True, linewidths=0.4, ax=ax)
    ax.set_title(f"Correlation matrix ({method})")
    _show_fig(fig, key, "correlation")

    thr = st.number_input("List pairs with absolute correlation above", 0.0, 1.0, 0.9, 0.05, key=_k(key, "co_thr"))
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().reset_index()
    pairs.columns = ["attribute 1", "attribute 2", "correlation"]
    pairs = pairs[pairs["correlation"].abs() >= thr].sort_values("correlation", key=abs, ascending=False)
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
    tab = pd.DataFrame({"value": vc.index.map(lambda v: "(missing)" if pd.isna(v) else v).astype(str),
                        "count": vc.values})
    tab["%"] = (tab["count"] / tab["count"].sum() * 100).round(2)
    tab["cumulative %"] = tab["%"].cumsum().round(2)
    m = st.columns(3)
    m[0].metric("Distinct values", int(df[col].nunique(dropna=True)))
    m[1].metric("Most frequent", str(tab["value"].iloc[0]) if len(tab) else "-")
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
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 20:
        st.warning(f"`{col}` looks continuous ({s.nunique()} distinct values). Classification needs a discrete target: "
                   "use 'Discretize target' in the preprocessing phase.")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.histplot(_clean(s), bins=30, ax=ax)
        ax.set_title(f"Distribution of {col}")
        _show_fig(fig, key, "target_hist")
        return
    vc = s.value_counts(dropna=False)
    tab = pd.DataFrame({"class": vc.index.map(lambda v: "(missing)" if pd.isna(v) else v).astype(str),
                        "count": vc.values})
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
    fig, ax = plt.subplots(figsize=(5.5, 4))
    if kind == "Bar chart":
        bars = ax.bar(tab["class"], tab["count"], color=colors)
        ax.bar_label(bars, labels=[f"{p}%" for p in tab["%"]])
        ax.set_ylabel("count")
    else:
        ax.pie(tab["count"], labels=tab["class"], colors=colors, autopct="%1.1f%%", startangle=90,
               wedgeprops=dict(width=0.45) if kind == "Donut chart" else None)
        ax.axis("equal")
    ax.set_title(f"Class balance: {col}")
    _show_fig(fig, key, "target_balance")
