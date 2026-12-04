from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from modules import explore as viz


class FakeColumn:
    def metric(self, *args, **kwargs):
        pass

    def multiselect(self, label, options, default=None, **kwargs):
        if label == "Columns":
            return list(options)
        if label == "Columns on the map":
            return list(options)
        if label == "Attributes (max 6)":
            return list(options[:2])
        return []

    def checkbox(self, label, value=False, **kwargs):
        return value

    def number_input(self, label, *args, **kwargs):
        if label == "Rows to draw (sample)":
            return args[1]
        if label == "Min missing %":
            return 0
        if label == "Rows to show":
            return 10
        return args[1] if len(args) > 1 else 0

    def selectbox(self, label, options, index=0, **kwargs):
        if label == "Y axis":
            return options[index]
        return options[index]

    def radio(self, label, options, **kwargs):
        return options[0]

    def slider(self, label, *args, **kwargs):
        return args[2]


def no_streamlit_context(monkeypatch, columns=None):
    monkeypatch.setattr(viz.st, "columns", lambda *args, **kwargs: columns or [FakeColumn()] * 5)
    for name in (
        "caption",
        "dataframe",
        "info",
        "subheader",
        "success",
    ):
        monkeypatch.setattr(viz.st, name, lambda *args, **kwargs: None)


def test_boolean_conversion_accepts_bool_string_numeric_and_missing_values():
    df = pd.DataFrame(
        {"flag": [True, False, " True ", "false", 1, 0, "1", "0", None, pd.NA]}
    )

    result = viz.apply_type_changes(df, {"flag": "boolean"})

    assert str(result["flag"].dtype) == "boolean"
    assert result["flag"].tolist() == [
        True, False, True, False, True, False, True, False, pd.NA, pd.NA
    ]


def test_boolean_conversion_rejects_unrecognized_values():
    df = pd.DataFrame({"flag": ["true", "perhaps", "0"]})

    with pytest.raises(ValueError, match="Unsupported value"):
        viz.apply_type_changes(df, {"flag": "boolean"})

    assert df["flag"].tolist() == ["true", "perhaps", "0"]


def test_counts_decodes_arff_byte_categories():
    result = viz._counts(
        pd.Series([b"sunny", b"rainy", b"sunny"]),
        top_n=10,
        group_other=False,
        include_na=False,
        order="Count (desc)",
    )

    assert result.to_dict() == {"sunny": 2, "rainy": 1}


def test_category_chart_handles_no_values(monkeypatch):
    no_streamlit_context(monkeypatch)
    monkeypatch.setattr(
        viz.st,
        "columns",
        lambda *args, **kwargs: [FakeColumn() for _ in range(5)],
    )
    shown = []
    monkeypatch.setattr(viz, "_show_fig", lambda fig, *args: shown.append(fig))

    viz._draw_category(
        pd.DataFrame({"category": [None, None]}),
        "Bar chart",
        ["category"],
        {"w": 4, "h": 3, "ncols": 1, "palette": "deep", "grid": False, "title": ""},
        "test",
    )

    assert len(shown) == 1
    assert "No values available to display" in shown[0].axes[0].texts[0].get_text()
    assert not shown[0].axes[0].axison
    plt.close(shown[0])


def test_missing_heatmap_accepts_datasets_with_fewer_than_ten_rows(monkeypatch):
    no_streamlit_context(monkeypatch)
    input_calls = []
    column = FakeColumn()
    original_number_input = column.number_input

    def record_number_input(label, *args, **kwargs):
        input_calls.append((label, args))
        if label == "Rows to draw (sample)":
            return args[1]
        return original_number_input(label, *args, **kwargs)

    column.number_input = record_number_input
    monkeypatch.setattr(viz.st, "columns", lambda *args, **kwargs: [column] * 5)
    monkeypatch.setattr(
        viz.st,
        "radio",
        lambda label, options, **kwargs: (
            "Missing-data map (heatmap)" if label == "Chart" else options[0]
        ),
    )
    shown = []
    monkeypatch.setattr(viz, "_show_fig", lambda fig, *args: shown.append(fig))

    viz._missing(
        pd.DataFrame({"value": [1, None, 3, 4, 5]}),
        "test",
    )

    heatmap_call = next(call for call in input_calls if call[0] == "Rows to draw (sample)")
    assert heatmap_call[1][:2] == (1, 5)
    assert heatmap_call[1][2] == 5
    assert len(shown) == 1
    plt.close(shown[0])


def test_numeric_plot_failure_does_not_leave_title_name_unbound(monkeypatch):
    no_streamlit_context(monkeypatch)
    shown = []
    monkeypatch.setattr(viz, "_show_fig", lambda fig, *args: shown.append(fig))
    monkeypatch.setattr(
        pd.DataFrame,
        "replace",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("bad data")),
    )

    viz._draw_numeric(
        pd.DataFrame({"value": [1, 2, 3]}),
        "Histogram",
        ["value"],
        "One plot per attribute",
        None,
        {},
        {"w": 3, "h": 2, "ncols": 1, "palette": "deep", "grid": True, "title": ""},
        "test",
    )

    assert shown[0].axes[0].get_title() == "Histogram: value"
    assert "Cannot draw: bad data" in shown[0].axes[0].texts[0].get_text()
    plt.close(shown[0])


@pytest.mark.parametrize(
    ("frame", "expected_warning"),
    [
        (pd.DataFrame({"x": [None, None], "y": [1, 2]}), "No valid rows"),
        (pd.DataFrame({"x": [1, 1], "y": [3, 4]}), "two distinct values"),
    ],
)
def test_scatter_rejects_empty_or_constant_data_before_plotting(
    monkeypatch, frame, expected_warning
):
    warnings = []
    monkeypatch.setattr(viz.st, "columns", lambda *args, **kwargs: [FakeColumn() for _ in range(4)])
    monkeypatch.setattr(viz.st, "warning", warnings.append)
    monkeypatch.setattr(
        viz.st,
        "selectbox",
        lambda label, options, index=0, **kwargs: options[0] if label == "X axis" else options[1],
    )
    monkeypatch.setattr(
        viz.st,
        "number_input",
        lambda label, *args, **kwargs: 5000,
    )
    monkeypatch.setattr(viz.st, "slider", lambda label, *args, **kwargs: args[2])
    monkeypatch.setattr(viz.st, "checkbox", lambda *args, **kwargs: False)
    monkeypatch.setattr(viz.st, "multiselect", lambda *args, **kwargs: [])

    viz._draw_scatter(
        frame,
        ["x", "y"],
        [],
        {"w": 4, "h": 3, "palette": "deep", "grid": False, "title": ""},
        "test",
    )

    assert len(warnings) == 1
    assert expected_warning in warnings[0]


def test_pair_plot_limits_rows_used(monkeypatch):
    columns = [FakeColumn() for _ in range(3)]
    monkeypatch.setattr(viz.st, "columns", lambda *args, **kwargs: columns)
    row_limit = []

    def number_input(label, *args, **kwargs):
        if label == "Max rows used":
            row_limit.append(args[1])
            return args[2]
        return args[1]

    monkeypatch.setattr(viz.st, "number_input", number_input)
    monkeypatch.setattr(viz.st, "warning", lambda *args, **kwargs: None)
    monkeypatch.setattr(viz.st, "info", lambda *args, **kwargs: None)
    figure, _ = plt.subplots()
    pairplot_data = []
    monkeypatch.setattr(
        viz.sns,
        "pairplot",
        lambda data, **kwargs: pairplot_data.append(data) or SimpleNamespace(figure=figure),
    )
    monkeypatch.setattr(viz, "_show_fig", lambda *args, **kwargs: None)

    viz._draw_pair(
        pd.DataFrame({"x": range(3000), "y": range(3000)}),
        ["x", "y"],
        [],
        {"palette": "deep", "title": ""},
        "test",
    )

    assert row_limit == [2_000]
    assert len(pairplot_data[0]) <= 2_000
    plt.close(figure)
