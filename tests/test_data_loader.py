import io
from pathlib import Path

import pandas as pd
import pytest
import xlwt
from openpyxl import Workbook

from modules.data_loader import (
    DataLoadingError,
    SUPPORTED_FORMATS,
    get_extension,
    get_filename,
    load_arff,
    load_csv,
    load_data,
    load_excel,
    read_file,
    validate_dataframe,
    validate_file_content,
    validate_file_size,
)


def named_bytes(name, content):
    file = io.BytesIO(content)
    file.name = name
    return file


def test_format_constants_and_filename_helpers():
    assert SUPPORTED_FORMATS == {".csv", ".xlsx", ".xls", ".arff"}
    assert get_extension("sample.CSV") == ".csv"
    assert get_filename(r"C:\data\sample.csv") == "sample.csv"
    assert get_filename(named_bytes("sample.csv", b"a,b\n1,2\n")) == "sample.csv"
    assert get_filename(io.BytesIO(b"data")) == "uploaded_file"


def test_validate_file_size_for_stream_and_path():
    assert validate_file_size(io.BytesIO(b"abc")) is None
    with pytest.raises(DataLoadingError, match="empty"):
        validate_file_size(io.BytesIO(b""))

    with pytest.raises(DataLoadingError, match="Unable to access"):
        validate_file_size(r"C:\does-not-exist\data.csv")


def test_read_file_is_reset_and_returns_bytes():
    file = io.BytesIO(b"a,b\n1,2\n")
    file.seek(1)
    assert read_file(file) == b"a,b\n1,2\n"
    assert file.tell() == 0


@pytest.mark.parametrize(
    ("df", "message"),
    [
        (None, "valid dataset"),
        (pd.DataFrame(), "empty"),
        (pd.DataFrame(index=[0]), "empty"),
    ],
)
def test_validate_dataframe_rejects_invalid_frames(df, message):
    with pytest.raises(DataLoadingError, match=message):
        validate_dataframe(df)


def test_validate_dataframe_allows_export_index_and_rejects_bad_headers_and_duplicates():
    unnamed_df = validate_dataframe(pd.DataFrame([[1]], columns=["Unnamed: 0"]))
    assert unnamed_df.columns.tolist() == ["Unnamed: 0"]

    with pytest.raises(DataLoadingError, match="empty column names"):
        validate_dataframe(pd.DataFrame([[1]], columns=[""]))

    with pytest.raises(DataLoadingError, match="Duplicate"):
        validate_dataframe(pd.DataFrame([[1, 2]], columns=["x", " x"]))


def test_validate_dataframe_drops_all_null_rows_and_returns_clean_frame():
    df = pd.DataFrame({"x": [1, None], " y ": ["a", None]})
    cleaned = validate_dataframe(df)
    assert cleaned.shape == (1, 2)
    assert cleaned.columns.tolist() == ["x", "y"]


def test_load_csv_supports_auto_delimiter_and_load_data():
    content = b"name;age\nAlice;30\nBob;25\n"
    df = load_csv(content)
    assert df.to_dict("records") == [{"name": "Alice", "age": 30}, {"name": "Bob", "age": 25}]

    file = named_bytes("people.csv", content)
    loaded = load_data(file)
    assert loaded.shape == (2, 2)
    assert file.tell() == 0


def test_load_csv_rejects_bad_encoding_and_malformed_csv():
    with pytest.raises(DataLoadingError, match="Unable to decode"):
        load_csv(b"\xff", encoding="utf-8")

    with pytest.raises(DataLoadingError, match="Unknown CSV encoding"):
        load_csv(b"a,b\n1,2\n", encoding="not-an-encoding")

    with pytest.raises(DataLoadingError, match="Could not parse"):
        load_csv(b'a,b\n"unterminated,2\n')


def test_xlsx_load_and_formula_and_multi_sheet_validation():
    workbook = Workbook()
    workbook.active.title = "Data"
    workbook.active.append(["name", "score"])
    workbook.active.append(["Alice", 10])
    buffer = io.BytesIO()
    workbook.save(buffer)
    content = buffer.getvalue()

    df = load_excel(content, ".xlsx")
    assert df.to_dict("records") == [{"name": "Alice", "score": 10}]

    formula_workbook = Workbook()
    formula_workbook.active["A1"] = "=1+1"
    formula_buffer = io.BytesIO()
    formula_workbook.save(formula_buffer)
    with pytest.raises(DataLoadingError, match="Formula detected"):
        load_excel(formula_buffer.getvalue(), ".xlsx")

    multi_workbook = Workbook()
    multi_workbook.active.title = "One"
    multi_workbook.create_sheet("Two")
    multi_buffer = io.BytesIO()
    multi_workbook.save(multi_buffer)
    with pytest.raises(DataLoadingError, match="2 worksheets"):
        load_excel(multi_buffer.getvalue(), ".xlsx")


def test_xlsx_load_skips_title_and_study_metadata_rows():
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Data"
    sheet.append(["Study dataset 2026"])
    sheet.append(["Type of study: Survey"])
    sheet.append(["participant", "age", "answer"])
    sheet.append(["Alice", 30, "Yes"])
    sheet.append(["Bob", 25, "No"])
    buffer = io.BytesIO()
    workbook.save(buffer)

    df = load_excel(buffer.getvalue(), ".xlsx")
    assert df.columns.tolist() == ["participant", "age", "answer"]
    assert df.to_dict("records") == [
        {"participant": "Alice", "age": 30, "answer": "Yes"},
        {"participant": "Bob", "age": 25, "answer": "No"},
    ]


def test_xlsx_load_skips_blank_formatting_column():
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Data"
    sheet.append([None, "Excel Sample Data"])
    sheet.append([None, "Project Management Data"])
    sheet.append([None, "Project Name", "Task Name", "Assigned to"])
    sheet.append([None, "Marketing", "Market Research", "Alice"])
    buffer = io.BytesIO()
    workbook.save(buffer)

    df = load_excel(buffer.getvalue(), ".xlsx")
    assert df.columns.tolist() == ["Project Name", "Task Name", "Assigned to"]
    assert df.iloc[0].tolist() == ["Marketing", "Market Research", "Alice"]


def test_xls_load_round_trip():
    workbook = xlwt.Workbook()
    sheet = workbook.add_sheet("Data")
    sheet.write(0, 0, "name")
    sheet.write(0, 1, "age")
    sheet.write(1, 0, "Alice")
    sheet.write(1, 1, 30)
    buffer = io.BytesIO()
    workbook.save(buffer)
    df = load_excel(buffer.getvalue(), ".xls")
    assert df.to_dict("records") == [{"name": "Alice", "age": 30}]


def test_arff_load_decodes_nominal_bytes():
    content = b"""@relation weather
@attribute outlook {sunny,rainy}
@attribute temperature numeric
@data
sunny,30
rainy,20
"""
    df = load_arff(content)
    assert df["outlook"].tolist() == ["sunny", "rainy"]
    assert df["temperature"].tolist() == [30.0, 20.0]


def test_arff_rejects_unsupported_attribute_and_invalid_structure():
    content = b"""@relation test
@attribute createdate date
@data
2020-01-01
"""
    with pytest.raises(DataLoadingError, match="Unsupported ARFF"):
        load_arff(content)

    with pytest.raises(DataLoadingError, match="Could not read"):
        load_arff(b"@relation broken\n")


@pytest.mark.parametrize(
    ("content", "extension", "message"),
    [
        (b"PK\x03\x04fake", ".csv", "Excel data"),
        (bytes.fromhex("D0CF11E0A1B11AE1") + b"fake", ".arff", "Excel data"),
        (b"not a workbook", ".xlsx", "does not match an XLSX"),
        (b"not a workbook", ".xls", "does not match an XLS"),
        (b"@relation x\n", ".arff", "valid ARFF"),
        (b"@relation x\n@attribute a numeric\n@data\n1\n", ".csv", "ARFF file"),
    ],
)
def test_validate_file_content_rejects_mismatches(content, extension, message):
    with pytest.raises(DataLoadingError, match=message):
        validate_file_content(content, extension)


def test_load_data_loads_real_csv_files():
    project_root = Path(__file__).resolve().parents[1]
    df = load_data(project_root / "data" / "Student_performance_data.csv")
    assert not df.empty
    assert len(df.columns) > 0

    housing_df = load_data(project_root / "data" / "housing_data2.csv")
    assert "Unnamed: 0" in housing_df.columns

    with pytest.raises(DataLoadingError, match="Could not parse this CSV"):
        load_data(project_root / "data" / "email.csv")


def test_load_data_rejects_unsupported_empty_and_excel_formula_files():
    with pytest.raises(DataLoadingError, match="Unsupported format"):
        load_data(named_bytes("data.txt", b"x"))

    with pytest.raises(DataLoadingError, match="empty"):
        load_data(named_bytes("data.csv", b""))

    workbook = Workbook()
    workbook.active["A1"] = "=1+1"
    buffer = io.BytesIO()
    workbook.save(buffer)
    with pytest.raises(DataLoadingError, match="Formula detected"):
        load_data(named_bytes("data.xlsx", buffer.getvalue()))
