import pandas as pd
from streamlit.testing.v1 import AppTest


def test_explore_hides_removed_options():
    script = """
import pandas as pd
from modules.explore import render_explore

render_explore(
    pd.DataFrame({
        "value": [1, 2, 3],
        "value2": [3, 5, 7],
        "group": ["a", "b", "a"],
    }),
    key="exp",
)
"""
    app = AppTest.from_string(script, default_timeout=30).run(timeout=30)
    assert not app.exception

    app.radio(key="exp_section").set_value("Statistics").run(timeout=30)
    assert not app.exception
    assert not any(item.label in {"Skewness", "Kurtosis"} for item in app.checkbox)

    app.radio(key="exp_section").set_value("Missing values").run(timeout=30)
    assert not app.exception
    assert "Missing-data map (heatmap)" not in app.radio(key="exp_ms_chart").options

    app.radio(key="exp_section").set_value("Charts").run(timeout=30)
    assert not app.exception
    charts = ["Histogram", "Box plot", "Bar chart", "Pie chart", "Scatter plot"]
    assert app.selectbox(key="exp_chart_type").options == charts
    assert not any(item.label == "Palette" for item in app.selectbox)

    app.radio(key="exp_section").set_value("Correlation").run(timeout=30)
    assert not app.exception
    assert app.radio(key="exp_co_method").options == ["pearson"]
