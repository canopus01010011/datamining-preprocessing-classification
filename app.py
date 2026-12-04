import streamlit as st
import pandas as pd

from modules.data_loader import DataLoadingError, load_data
from modules.explore import render_explore

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="NeuroData | Data Mining Studio",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# THEME / CUSTOM CSS
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #07131f;
        --panel: #0d2030;
        --panel-2: #10283a;
        --border: #1b3b50;
        --text: #e8f4fb;
        --muted: #91adbf;
        --cyan: #39d9d0;
        --blue: #4d9fff;
        --green: #43e0a0;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 85% 0%, rgba(35, 117, 160, 0.16), transparent 30%),
            radial-gradient(circle at 5% 15%, rgba(28, 196, 166, 0.08), transparent 25%),
            var(--bg);
        color: var(--text);
    }

    [data-testid="stSidebar"] {
        background: #081925;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * {
        color: var(--text);
    }

    .brand {
        padding: 8px 0 22px 0;
    }

    .brand-mark {
        display: inline-flex;
        width: 42px;
        height: 42px;
        align-items: center;
        justify-content: center;
        border-radius: 13px;
        background: linear-gradient(135deg, #39d9d0, #4d9fff);
        color: #061521;
        font-size: 22px;
        font-weight: 800;
        margin-right: 10px;
        box-shadow: 0 0 24px rgba(57, 217, 208, 0.18);
    }

    .brand-name {
        display: inline-block;
        vertical-align: middle;
        font-size: 19px;
        font-weight: 800;
        letter-spacing: -0.5px;
    }

    .brand-sub {
        color: var(--muted);
        font-size: 11px;
        letter-spacing: 2px;
        margin: 8px 0 0 2px;
        text-transform: uppercase;
    }

    .topline {
        color: var(--cyan);
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .hero-title {
        font-size: 32px;
        font-weight: 800;
        letter-spacing: -1.1px;
        line-height: 1.2;
        margin: 0;
        color: var(--text);
    }

    .hero-description {
        color: var(--muted);
        font-size: 14px;
        margin-top: 10px;
        margin-bottom: 22px;
    }

    .panel {
        background: linear-gradient(145deg, rgba(16, 40, 58, 0.96), rgba(10, 29, 44, 0.96));
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 16px;
    }

    .panel-title {
        color: var(--text);
        font-size: 15px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .panel-caption {
        color: var(--muted);
        font-size: 12px;
        margin-bottom: 15px;
    }

    .metric-card {
        background: rgba(13, 32, 48, 0.9);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 17px 18px;
        min-height: 105px;
    }

    .metric-label {
        color: var(--muted);
        font-size: 12px;
        margin-bottom: 9px;
    }

    .metric-value {
        color: var(--text);
        font-size: 25px;
        font-weight: 800;
    }

    .metric-note {
        color: var(--cyan);
        font-size: 11px;
        margin-top: 5px;
    }

    .status-pill {
        display: inline-block;
        color: #63edb5;
        background: rgba(67, 224, 160, 0.10);
        border: 1px solid rgba(67, 224, 160, 0.25);
        border-radius: 20px;
        padding: 5px 10px;
        font-size: 11px;
        font-weight: 600;
    }

    .step {
        color: var(--muted);
        font-size: 12px;
        padding: 9px 10px;
        border-radius: 9px;
        margin: 3px 0;
    }

    .step-active {
        background: rgba(57, 217, 208, 0.10);
        color: var(--cyan);
        border: 1px solid rgba(57, 217, 208, 0.18);
        font-weight: 700;
    }

    .stButton > button {
        border-radius: 10px;
        border: 1px solid #28657c;
        background: linear-gradient(135deg, #1e9eaa, #247bd0);
        color: white;
        font-weight: 700;
        min-height: 42px;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        border-color: var(--cyan);
        box-shadow: 0 0 18px rgba(57, 217, 208, 0.16);
        color: white;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid var(--border);
    }

    .stTabs [data-baseweb="tab"] {
        color: var(--muted);
        border-radius: 8px 8px 0 0;
    }

    .stTabs [aria-selected="true"] {
        color: var(--cyan) !important;
    }

    .small-muted {
        color: var(--muted);
        font-size: 12px;
    }

    #MainMenu, footer, header { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "Overview"

if "data" not in st.session_state:
    st.session_state.data = None

if "filename" not in st.session_state:
    st.session_state.filename = None

if "target" not in st.session_state:
    st.session_state.target = None

if "trained" not in st.session_state:
    st.session_state.trained = False


def go_to(page_name):
    st.session_state.page = page_name


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <span class="brand-mark">N</span>
            <span class="brand-name">NeuroData</span>
            <div class="brand-sub">Data Mining Studio</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**WORKSPACE**")

    pages = [
        ("Overview", "⌂"),
        ("Import Data", "⇧"),
        ("Explore", "◫"),
        ("Preprocess", "⚙"),
        ("Train Models", "◈"),
        ("Evaluation", "▥"),
        ("Prediction", "✦"),
    ]

    for page_name, icon in pages:
        selected = st.session_state.page == page_name
        label = f"{icon}  {page_name}"
        if st.button(
            label,
            key=f"nav_{page_name}",
            use_container_width=True,
            type="primary" if selected else "secondary",
        ):
            go_to(page_name)
            st.rerun()

    st.markdown("---")
    st.markdown("**CURRENT DATASET**")

    if st.session_state.data is not None:
        st.markdown(
            f"<span class='status-pill'>● Dataset loaded</span>",
            unsafe_allow_html=True,
        )
        st.caption(st.session_state.filename)
        st.caption(
            f"{st.session_state.data.shape[0]:,} rows · "
            f"{st.session_state.data.shape[1]} columns"
        )
        st.caption(f"Target: {st.session_state.target or 'Not selected'}")
    else:
        st.markdown(
            "<span class='small-muted'>No dataset imported yet</span>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.caption("NeuroData · Academic Data Mining Project")


# ---------------------------------------------------------
# SHARED HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="topline">DATA SCIENCE WORKSPACE / CLASSIFICATION</div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# OVERVIEW PAGE
# ---------------------------------------------------------
if st.session_state.page == "Overview":
    st.markdown(
        """
        <h1 class="hero-title">Turn raw data into<br>
        <span style="color:#39d9d0;">meaningful predictions.</span></h1>
        <p class="hero-description">
        Explore datasets, prepare features, train classification models,
        and evaluate results in one interactive workspace.
        </p>
        """,
        unsafe_allow_html=True,
    )

    a, b, c = st.columns(3)
    with a:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-label">WORKFLOW</div>
                <div class="metric-value">06</div>
                <div class="metric-note">Integrated stages</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-label">CLASSIFIERS</div>
                <div class="metric-value">04</div>
                <div class="metric-note">KNN · NB · C4.5 · CART</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-label">USER CONTROL</div>
                <div class="metric-value">100%</div>
                <div class="metric-note">Choose each processing step</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    left, right = st.columns([1.35, 1])

    with left:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">Start a new analysis</div>
                <div class="panel-caption">
                    Import a dataset to begin the classification workflow.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("＋  Import a dataset", use_container_width=True):
            go_to("Import Data")
            st.rerun()

    with right:
        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">Your workflow</div>
                <div class="panel-caption">A transparent, user-guided process</div>
                <div class="step">01 &nbsp; Import dataset</div>
                <div class="step">02 &nbsp; Explore and select target</div>
                <div class="step">03 &nbsp; Configure preprocessing</div>
                <div class="step">04 &nbsp; Train classifiers</div>
                <div class="step">05 &nbsp; Evaluate performance</div>
                <div class="step">06 &nbsp; Predict new observations</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------
# IMPORT PAGE
# ---------------------------------------------------------
elif st.session_state.page == "Import Data":
    st.markdown(
        """
        <h1 class="hero-title">Import dataset</h1>
        <p class="hero-description">
        Upload a CSV, Excel, or ARFF file to begin your analysis.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="panel">
            <div class="panel-title">Dataset source</div>
            <div class="panel-caption">
                Supported formats: CSV, XLSX, ARFF
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Choose a dataset",
        type=["csv", "xlsx", "xls", "arff"],
        help="Excel files must contain exactly one worksheet.",
    )

    if uploaded_file is not None:
        try:
            df = load_data(uploaded_file)

            st.session_state.data = df
            st.session_state.filename = uploaded_file.name
            st.session_state.target = None
            st.session_state.trained = False

            st.success(f"Successfully loaded {uploaded_file.name}")
            st.dataframe(df.head(10), use_container_width=True)

            x, y, z = st.columns(3)
            x.metric("Rows", f"{df.shape[0]:,}")
            y.metric("Columns", df.shape[1])
            z.metric("Missing cells", int(df.isna().sum().sum()))

            if st.button("Continue to exploration →"):
                go_to("Explore")
                st.rerun()

        except DataLoadingError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Could not load this file: {error}")

# ---------------------------------------------------------
# EXPLORE PAGE
# ---------------------------------------------------------
elif st.session_state.page == "Explore":
    st.markdown(
        """
        <h1 class="hero-title">Explore your data</h1>
        <p class="hero-description">
        Understand the dataset before selecting preprocessing methods.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.data is None:
        st.warning("Import a dataset first.")
        if st.button("Go to Import"):
            go_to("Import Data")
            st.rerun()
    else:
        df = st.session_state.data

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Select target column**")
        st.session_state.target = st.selectbox(
            "Target",
            options=list(df.columns),
            index=(
                list(df.columns).index(st.session_state.target)
                if st.session_state.target in df.columns
                else 0
            ),
        )
        st.markdown("</div>", unsafe_allow_html=True)

        render_explore(df, target=st.session_state.target, key="explore")

# ---------------------------------------------------------
# PREPROCESS PAGE
# ---------------------------------------------------------
elif st.session_state.page == "Preprocess":
    st.markdown(
        """
        <h1 class="hero-title">Preprocess data</h1>
        <p class="hero-description">
        Configure each transformation. Nothing is applied without your choice.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.data is None:
        st.warning("Import a dataset first.")
    else:
        df = st.session_state.data
        st.info("This page currently demonstrates the interface. Connect these controls to your preprocessing pipeline.")

        with st.expander("Missing values", expanded=True):
            missing_cols = list(df.columns[df.isna().any()])
            st.write(f"Columns with missing values: {missing_cols or 'None'}")
            missing_strategy = st.selectbox(
                "Imputation strategy",
                ["Mean", "Median", "Most frequent", "Constant", "Drop rows"],
            )
            st.multiselect("Apply to columns", missing_cols, key="missing_columns")
            st.button("Apply missing-value strategy", key="apply_missing")

        with st.expander("Categorical encoding"):
            categorical_cols = list(
                df.select_dtypes(include=["object", "category", "bool"]).columns
            )
            st.multiselect(
                "Categorical columns",
                categorical_cols,
                key="encoding_columns",
            )
            st.selectbox(
                "Encoding method",
                ["One-hot encoding", "Ordinal encoding"],
                key="encoding_method",
            )
            st.button("Apply encoding", key="apply_encoding")

        with st.expander("Scaling"):
            numeric_cols = list(df.select_dtypes(include="number").columns)
            st.multiselect("Numerical columns", numeric_cols, key="scale_columns")
            st.selectbox(
                "Scaling method",
                ["StandardScaler", "MinMaxScaler", "RobustScaler", "No scaling"],
            )
            st.button("Apply scaling", key="apply_scaling")

        with st.expander("Outlier analysis"):
            st.selectbox("Detection method", ["IQR", "Z-score", "Modified Z-score"])
            st.radio(
                "Treatment",
                ["Keep", "Remove", "Cap", "Compare treatments"],
                horizontal=True,
            )
            st.button("Detect outliers", key="detect_outliers")

        st.markdown("**Preprocessing history**")
        st.caption("Applied operations will be listed here when the backend is connected.")

# ---------------------------------------------------------
# TRAIN PAGE
# ---------------------------------------------------------
elif st.session_state.page == "Train Models":
    st.markdown(
        """
        <h1 class="hero-title">Train models</h1>
        <p class="hero-description">
        Configure the training process and select classification algorithms.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.data is None:
        st.warning("Import a dataset first.")
    else:
        st.info("Training is not connected yet. These are the planned model controls.")

        col1, col2 = st.columns(2)
        with col1:
            st.selectbox("Train/test split", ["80 / 20", "70 / 30", "75 / 25"])
            st.number_input("Random state", min_value=0, value=42)
        with col2:
            st.selectbox("Validation strategy", ["Hold-out", "Cross-validation"])
            st.selectbox("Cross-validation folds", [3, 5, 10])

        st.markdown("**Select classifiers**")
        model_options = st.multiselect(
            "Models",
            ["KNN", "Naïve Bayes", "C4.5", "CART"],
            default=["KNN", "Naïve Bayes", "C4.5", "CART"],
        )

        with st.expander("KNN settings"):
            st.slider("Number of neighbors (K)", 1, 25, 5)
            st.selectbox("Distance metric", ["Euclidean", "Manhattan"])

        with st.expander("Naïve Bayes settings"):
            st.selectbox(
                "Variant",
                ["Gaussian", "Multinomial", "Bernoulli", "Categorical"],
            )

        with st.expander("Decision tree settings"):
            st.slider("Maximum depth", 1, 30, 5)
            st.checkbox("Enable pruning")

        if st.button("Train selected models", use_container_width=True):
            if not model_options:
                st.warning("Select at least one model.")
            else:
                st.session_state.trained = True
                st.success("UI action received. Connect this button to your training module.")

# ---------------------------------------------------------
# EVALUATION PAGE
# ---------------------------------------------------------
elif st.session_state.page == "Evaluation":
    st.markdown(
        """
        <h1 class="hero-title">Model evaluation</h1>
        <p class="hero-description">
        Compare classification performance and inspect model errors.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.trained:
        st.info("Train at least one model to view evaluation results.")
    else:
        st.warning("Placeholder results — replace with actual metrics from your evaluation module.")

        example_results = pd.DataFrame({
            "Model": ["KNN", "Naïve Bayes", "C4.5", "CART"],
            "Accuracy": [0.84, 0.78, 0.86, 0.85],
            "Macro F1": [0.81, 0.75, 0.83, 0.82],
            "Training time (s)": [0.12, 0.03, 0.09, 0.07],
        })

        st.dataframe(example_results, use_container_width=True)
        st.bar_chart(example_results.set_index("Model")[["Accuracy", "Macro F1"]])

        st.selectbox(
            "Inspect model",
            ["KNN", "Naïve Bayes", "C4.5", "CART"],
        )
        st.caption("Add the confusion matrix and classification report here.")

# ---------------------------------------------------------
# PREDICTION PAGE
# ---------------------------------------------------------
elif st.session_state.page == "Prediction":
    st.markdown(
        """
        <h1 class="hero-title">Predict a new observation</h1>
        <p class="hero-description">
        Enter feature values and use a trained model to predict the target class.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.data is None:
        st.warning("Import a dataset first.")
    elif not st.session_state.trained:
        st.info("Train a model before making predictions.")
    else:
        df = st.session_state.data
        target = st.session_state.target
        features = [col for col in df.columns if col != target]

        st.selectbox("Model", ["KNN", "Naïve Bayes", "C4.5", "CART"])

        values = {}
        left, right = st.columns(2)

        for index, column in enumerate(features):
            container = left if index % 2 == 0 else right
            with container:
                series = df[column]

                if (
                    series.dtype == "object"
                    or str(series.dtype) == "category"
                    or series.dtype == "bool"
                ):
                    choices = list(series.dropna().unique())
                    values[column] = st.selectbox(
                        column,
                        choices if choices else ["Unknown"],
                        key=f"prediction_{column}",
                    )
                else:
                    median = float(series.median()) if series.notna().any() else 0.0
                    values[column] = st.number_input(
                        column,
                        value=median,
                        key=f"prediction_{column}",
                    )

        if st.button("Generate prediction", use_container_width=True):
            st.info("Connect this action to the fitted model pipeline.")
            st.write("Input observation:", values)

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown(
    """
    <div style="
        margin-top: 45px;
        padding-top: 16px;
        border-top: 1px solid #1b3b50;
        color: #7190a4;
        font-size: 11px;
        text-align: center;">
        NEURODATA · DATA MINING STUDIO · USER-GUIDED MACHINE LEARNING
    </div>
    """,
    unsafe_allow_html=True,
)