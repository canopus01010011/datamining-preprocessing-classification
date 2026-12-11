# data-mining-preprocessing-classification

An interactive machine learning application for dataset exploration, data preprocessing, classification, and model evaluation, featuring KNN, Naive Bayes, C4.5, and CART algorithms.

1 Import
• Types: .csv (let the user pick the separator), .xlsx/.xls (single sheet), .arff
• ARFF: data, meta = arff.loadarff(file) then pd.DataFrame(data). Pitfall: strings come
back as bytes (b'sunny'), so decode them: df[col] = df[col].str.decode('utf-8')
• Handle errors (wrong format, empty file) with st.error
• Add a "Reset to original data" button

2 Visualization
• Dataset table, shape (rows x columns), data types
• df.describe(), missing values per column, number of duplicates
• Class distribution of the target (bar chart)
• Histograms and boxplots (numeric), bar charts (categorical), correlation heatmap
• Selection of numeric vs categorical columns

3 Preprocessing 
Each step and method gets its own button and an options panel, and the DataFrame is shown again after each application.
Missing values
Duplicates
Outliers
Normalization
Discretization
Encoding
Column handling
Feature selection

4 Classification
Common to all: choose the target, choose the features, and choose a split mode (train/test with a % slider
and random_state, or cross-validation). 
The app must refuse to train if NaN or text values remain (show a
clear message to preprocess first, or auto-encode).
• KNN: parameters k and distance metric (euclidean/manhattan). Needs numeric and normalized data.
• Naive Bayes: GaussianNB (numeric) or CategoricalNB (encoded categorical). Explain the choice.
• CART: DecisionTreeClassifier(criterion="gini"), with parameters max_depth and min_samples_split.
• C4.5: scikit-learn has no real C4.5. Option 1: criterion="entropy" (information gain) and state clearly in
the report that it approximates C4.5. Option 2 (better for the oral): implement the gain ratio criterion
yourself (a small recursive tree class) or use the chefboost library. Teachers like this; it is optional but
valuable.
• Show the tree visualization (plot_tree or export_text).

5 Evaluation
• Accuracy, Precision, Recall, F1-score (macro/weighted), classification report
• Confusion matrix (heatmap)
• Optional but nice: ROC/AUC, cross-validation scores, training time
• Comparison table of all 4 models side by side, plus a bar chart
• Use whatever metrics were taught in your course

6 Prediction
• Auto-generate a form from the training columns: number inputs for numeric features, selectboxes (with
the original categories) for categorical ones.
• Apply the same preprocessing/encoders/scaler used in training, then call model.predict and show the
class (plus predict_proba).
• Let the user choose which trained model to use.
• Biggest pitfall: if you scale/encode the training data, the new input must go through the same fitted
objects. Store them in session_state["encoders"], or use a scikit-learn Pipeline.




# Evaluation, prediction, CART and history (Amira Senouci)

| File | What it does |
|---|---|
| `modules/evaluation.py` | `compute_metrics()`: builds the confusion matrix by counting, then derives TP/FP/FN, per-class precision / recall / F1 / support, accuracy and the macro averages. `weighted_scores()` adds the support-weighted averages. |
| `modules/prediction.py` | `input_schema()` builds the form from the ORIGINAL columns (number input or selectbox). `predict_instance()` sends the raw values through the preprocessing pipeline fitted on the training split, then returns the class, the probabilities (sum = 1, sorted) and the confidence. `out_of_range()` warns when a value is outside the training range (extrapolation). |
| `modules/algos/cart.py` | Own CART implementation: binary splits, Gini (or entropy), thresholds = midpoints between sorted distinct values, pre-pruning with max_depth / min_samples_split / min_samples_leaf, leaf probabilities, Graphviz export, decision path of one instance. |
| `modules/classifiers.py` | CART registered in `MODELS` and dispatched in `train_model()` / `predict_one()` (KNN, Naive Bayes and C4.5 untouched). |
| `modules/history.py` | Run history ("historique"): every training run (settings + scores) and every prediction, in the session and appended to `history/training_runs.csv` and `history/predictions.csv`. Shown at the bottom of the Evaluation and Prediction pages, with CSV download. |

Tests (no pytest needed, run from the project root):

```
python tests/test_cart.py                  # CART vs sklearn.tree.DecisionTreeClassifier
python tests/test_evaluation_prediction.py # metrics vs sklearn.metrics, prediction, history
```
