import pandas as pd

from modules import pipeline


def test_split_uses_same_ceil_rule_for_visible_and_actual_counts():
    df = pd.DataFrame({
        "feature": range(442),
        "target": ["a" if i % 2 == 0 else "b" for i in range(442)],
    })
    split = pipeline.split_data(df, "target", 0.20)
    assert split["split"]["n_test"] == 89
    assert split["split"]["n_train"] == 353