"""
modules/algos - one file per classification algorithm.

    knn.py          KNN owner: IMPLEMENTED (scikit-learn)
    naive_bayes.py  Naive Bayes teammate (Gaussian + Multinomial)
    c45.py          C4.5 + CART teammate
    cart.py         C4.5 + CART teammate

The stub files expose PARAMS (hyperparameter schema), train(), predict(),
predict_proba() and, for trees, export_tree(). knn.py has its own, complete
API (train(df, target, params, test_size), predict(trained, input_row),
accuracy_vs_k(...)): see its docstrings and INTEGRATION_GUIDE.md.
Training and prediction always go through the dispatchers in
modules/classifiers.py; only the "Choose k" chart calls knn.accuracy_vs_k().
"""
