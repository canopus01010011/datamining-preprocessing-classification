# Quarry · Data mining studio

A Streamlit app for a university data mining project: **import** a dataset,
**explore** it, **preprocess** it, **train** four classifiers (KNN, Naive Bayes,
C4.5, CART), **evaluate** them and **predict** new instances.

## Who edits what

| Path | Owner | Status | Contents |
|---|---|---|---|
| `app.py`, `state.py`, `.streamlit/`, `assets/` | Interface owner | done | entry point, session state, theme, CSS |
| `ui/` (`components.py`, `safe.py`, `demo_data.py`) | Interface owner | done | components, chart themes, safe calls to `modules/`, design-preview data |
| `views/` | Interface owner | done | the 6 pages |
| `modules/data_loader.py` | Visualization teammate | **real** | `load_data`, `DataLoadingError`, `SUPPORTED_FORMATS`, `MAX_FILE_SIZE` |
| `modules/explore.py` | Visualization teammate | **real** | `render_explore`, `type_correction_panel`, `apply_type_changes` |
| `modules/preprocessing.py` | Preprocessing teammate | stub | techniques + `PREPROCESSING_OPS` registry |
| `modules/algos/knn.py` | KNN (interface owner) | **real** | KNN with scikit-learn: train, predict, accuracy vs k |
| `modules/algos/naive_bayes.py` | Naive Bayes teammate | stub | Gaussian **and** Multinomial |
| `modules/algos/c45.py`, `modules/algos/cart.py` | C4.5 + CART teammate | stub | the two decision trees |
| `modules/classifiers.py` | C4.5 + CART teammate (single editor) | KNN wired | `MODELS` registry, `train_model`, `predict_one` |
| `modules/evaluation.py`, `modules/prediction.py` | Evaluation / prediction teammate | stub | metrics, prediction form, prediction with probabilities |
| `data/` | Team | | sample datasets (listed on the Import page) |
| `README.md`, `INTEGRATION_GUIDE.md`, `DESIGN_NOTES.md`, `requirements.txt` | Interface owner | done | docs |

**Rule:** never rename a function in `modules/` or change its signature or
return format without telling the interface owner. The full contract is in
[`INTEGRATION_GUIDE.md`](INTEGRATION_GUIDE.md).

## Status

* **Interface: complete.** Every page, widget, empty state, error state and
  prerequisite guard is implemented.
* **Import and Exploration use the real modules** (`data_loader.py`,
  `explore.py`) in every mode.
* **KNN is implemented** (`modules/algos/knn.py`, scikit-learn) and
  registered, so it can be trained, tuned with the "Choose k" chart and used
  on the Prediction page, in both modes. See "KNN: how it works" in
  `DESIGN_NOTES.md`.
* **The other modules are stubs on purpose.** Their functions raise
  `NotImplementedError` and the preprocessing registry is empty. The app still starts
  and never crashes: each missing piece shows a styled **"Not implemented
  yet · Waiting for modules/<file>.py"** card where its result will appear.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (usually http://localhost:8501).

### Two switches

| Switch | File | Default | Effect when `True` |
|---|---|---|---|
| `DEMO_MODE` | `ui/demo_data.py` | `False` | The pages that depend on stubs (Preprocessing registry, Modeling, Evaluation, Prediction) use fake data with the real formats, so the whole design can be reviewed. Import, Exploration and KNN still use the real modules. A Lime **DEMO MODE** badge shows in the sidebar. |
| `UNLOCK_ALL_STEPS` | `state.py` | `False` | Every step can be opened from the sidebar at any time. A page whose prerequisite is missing explains what is missing and links to the right step. With `False`, steps stay LOCKED until their input exists. |

Set both back to `False` before handing in the project.

## Project structure

```
app.py                     entry point: page config, CSS, sidebar stepper, routing
state.py                   every st.session_state key, its default and helpers
requirements.txt  README.md  INTEGRATION_GUIDE.md  DESIGN_NOTES.md
LICENSE  .gitignore
.streamlit/config.toml     theme (palette, Inter font, dark sidebar, 50 MB upload)
assets/styles.css          design tokens + component styles (incl. explore.py widgets)
data/                      sample datasets
ui/
  components.py            components, icons, Plotly + matplotlib themes, APP_NAME
  safe.py                  the only door to the stub modules (NotImplementedError -> "Waiting for" card)
  demo_data.py             DEMO_MODE switch + fake data for the design preview
views/                     one module per step, each exposes render()
  import_data.py  exploration.py  preprocessing.py
  modeling.py     evaluation.py   prediction.py
modules/                   LOGIC (teammates)
  data_loader.py           real
  explore.py               real
  preprocessing.py         stub
  classifiers.py           MODELS registry + train_model / predict_one (KNN wired, others TODO)
  evaluation.py            stub
  prediction.py            stub
  algos/
    knn.py                 real (scikit-learn)
    naive_bayes.py  c45.py  cart.py   stubs, one file per algorithm
```

`modules/` never imports `ui/` or `views/`. `views/` is deliberately not
called `pages/`: Streamlit would build its own navigation from a `pages/`
folder, which would clash with the custom stepper.

## Renaming the app

Change `APP_NAME` (and optionally `APP_TAGLINE`) at the top of
`ui/components.py`. The logo is `logo_svg()` in the same file.
